"""Stage B: robot expert bank.

One LoRA (+ AdaLN bias) set per training task, trained jointly with the base policy frozen
(`P = bank(task_idx)`), no per-task dataset filtering needed. After training it provides:

    bank.dense()            name -> [N_task, out, in]   parameter teacher  (DESIGN §5.2)
    bank(task_idx)          P dict                       function teacher   (DESIGN §5.3, L_func)
    bank.energies()         [N_task, n_layers]           layer-energy teacher (L_layer)
    HyperDecoder.init_atoms_from_bank(dit, bank.dense())  manifold dictionary init (§4.4)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .modules.lora_dit import LayerSpec, LoRADiT


class TaskLoRABank(nn.Module):
    def __init__(self, specs: List[LayerSpec], n_tasks: int):
        super().__init__()
        self.specs, self.n_tasks = specs, n_tasks
        self.A, self.B, self.db = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        for s in specs:
            key = s.name.replace(".", "__")
            A = torch.empty(n_tasks, s.rank, s.in_f)
            nn.init.kaiming_uniform_(A.view(-1, s.in_f), a=math.sqrt(5))
            self.A[key] = nn.Parameter(A)
            self.B[key] = nn.Parameter(torch.zeros(n_tasks, s.out_f, s.rank))
            if s.gen_bias:
                self.db[key] = nn.Parameter(torch.zeros(n_tasks, s.out_f))

    def forward(self, task_idx: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        P = {}
        for s in self.specs:
            key = s.name.replace(".", "__")
            e = {"A": self.A[key][task_idx], "B": self.B[key][task_idx]}
            if key in self.db:
                e["db"] = self.db[key][task_idx]
            P[s.name] = e
        return P

    def _spec(self, name: str) -> LayerSpec:
        for s in self.specs:
            if s.name == name:
                return s
        raise KeyError(name)

    def dense_layer(self, name: str, task_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Dense expert delta of ONE layer: [N or len(task_idx), out, in] (detached)."""
        s = self._spec(name)
        key = name.replace(".", "__")
        A, B = self.A[key], self.B[key]
        if task_idx is not None:
            A, B = A[task_idx], B[task_idx]
        return (torch.einsum("nor,nri->noi", B, A) / math.sqrt(s.rank)).detach()


    @torch.no_grad()
    def factorized_task_gram(self, name: str) -> torch.Tensor:
        """Return the task-task Gram matrix of dense LoRA deltas without materialising [N,out,in].

        D_n = B_n @ A_n / sqrt(r).  Then
            <D_n,D_m>_F = sum_{r,s} <B_n[:,r],B_m[:,s]> <A_n[r,:],A_m[s,:]> / r.
        This is mathematically identical to flattening every dense expert delta and computing X X^T,
        but its largest intermediates are only [N,N,r,r].
        """
        spec = self._spec(name)
        key = name.replace(".", "__")
        A = self.A[key].float()   # [N,r,in]
        B = self.B[key].float()   # [N,out,r]
        bb = torch.einsum("nor,mos->nmrs", B, B)
        aa = torch.einsum("nri,msi->nmrs", A, A)
        gram = (bb * aa).sum(dim=(-1, -2)) / float(spec.rank)
        return 0.5 * (gram + gram.t())

    @torch.no_grad()
    def factorized_pca(self, name: str):
        """Eigenvalues/eigenvectors of expert-delta covariance, descending.

        If X stacks flattened dense expert deltas as rows, this returns eigenpairs of X X^T.
        The eigenvalues therefore equal squared singular values of X.
        """
        gram = self.factorized_task_gram(name)
        vals, vecs = torch.linalg.eigh(gram)
        order = torch.argsort(vals, descending=True)
        vals = vals[order].clamp_min_(0)
        vecs = vecs[:, order]
        return vals, vecs

    @torch.no_grad()
    def pca_component_lowrank(
        self, name: str, task_coeff: torch.Tensor, out_rank: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact rank-``out_rank`` SVD factors of one PCA component, without a dense out×in SVD.

        The component used by the historical implementation is

            C = sum_n u_n D_n / sqrt(N)
              = sum_n u_n B_n A_n / sqrt(rank * N).

        Write C = L @ R by concatenating the weighted LoRA factors over tasks.
        Reduced QR decompositions of L and R.T turn the SVD into a small middle
        matrix whose size is at most ``active_tasks * rank``.  This is algebraically
        exact (up to ordinary floating-point/SVD sign ambiguity).

        Returns:
            atom_P: [r, out]
            atom_Q: [in, r]
        such that atom_P.T @ atom_Q.T is the best rank-r approximation of C.
        """
        spec = self._spec(name)
        key = name.replace(".", "__")
        A_all = self.A[key].float()          # [N,r,in]
        B_all = self.B[key].float()          # [N,out,r]
        coeff_all = task_coeff.to(device=A_all.device, dtype=A_all.dtype)
        n_total = max(1, A_all.shape[0])

        # Unused expert slots have exactly-zero B (B is zero-init and only indexed
        # task rows receive gradients).  Dropping them does not change C, while it
        # reduces the factorized SVD from max_tasks*rank to active_tasks*rank.
        active = B_all.square().sum(dim=(1, 2)) > 0
        active = active & (coeff_all.abs() > 0)
        if not bool(active.any()):
            r = min(int(out_rank), spec.in_f, spec.out_f)
            return (
                torch.zeros(r, spec.out_f, device=A_all.device, dtype=A_all.dtype),
                torch.zeros(spec.in_f, r, device=A_all.device, dtype=A_all.dtype),
            )

        A = A_all[active]
        B = B_all[active]
        coeff = coeff_all[active]

        # w^2 = |u_n| / sqrt(rank*N), so L@R reproduces C exactly.
        denom = math.sqrt(float(spec.rank * n_total))
        w = torch.sqrt(coeff.abs() / denom)
        sign = torch.sign(coeff)
        Bw = B * w[:, None, None]
        Aw = A * (sign * w)[:, None, None]

        # L: [out, n*r], R: [n*r, in]
        L = Bw.permute(1, 0, 2).reshape(spec.out_f, -1)
        R = Aw.reshape(-1, spec.in_f)

        # L = Ql Rl, R.T = Qr Rr -> C = Ql (Rl Rr.T) Qr.T
        Ql, Rl = torch.linalg.qr(L, mode="reduced")
        Qr, Rr = torch.linalg.qr(R.t(), mode="reduced")
        middle = Rl @ Rr.t()
        Um, S, Vh = torch.linalg.svd(middle, full_matrices=False)

        r = min(int(out_rank), S.numel())
        root = S[:r].clamp_min(0).sqrt()
        left = (Ql @ Um[:, :r]) * root[None, :]          # [out,r]
        right = (Qr @ Vh[:r].t()) * root[None, :]        # [in,r]
        return left.t().contiguous(), right.contiguous()

    @torch.no_grad()
    def dense(self) -> Dict[str, torch.Tensor]:
        return {s.name: self.dense_layer(s.name) for s in self.specs}

    @torch.no_grad()
    def energies(self) -> torch.Tensor:
        return torch.stack([self.dense_layer(s.name).flatten(1).norm(dim=-1) for s in self.specs], dim=-1)

    @torch.no_grad()
    def explained_variance(self, n_atoms: int) -> Dict[str, float]:
        """Fraction of expert-delta variance captured by the first n_atoms components.

        Uses the factorized task Gram matrix, avoiding a [N_task,out,in] dense tensor.
        """
        out = {}
        for s in self.specs:
            try:
                vals, _ = self.factorized_pca(s.name)
            except RuntimeError:
                continue
            out[s.name] = float(vals[:n_atoms].sum() / vals.sum().clamp_min(1e-12))
        return out
