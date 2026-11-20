import torch

LAMBDA_RETAIN = 1.0
LAMBDA_ENERGY = 0.2


def objective(z_retained, endpoint, model, df, variant, tau, incident_edges, target_retain):
    def repaired(value: torch.Tensor) -> torch.Tensor:
        return z_retained.index_add(0, endpoint, value)


    def loss_terms(value: torch.Tensor) -> dict[str, torch.Tensor]:
        z_tilde = repaired(value)
        deleted_scores = model.decode(z_tilde, df)
        if variant == "Z":
            forgetting = deleted_scores.pow(2).mean()
            forget_name = "L_Z"
        elif variant == "M":
            forgetting = torch.relu(deleted_scores - tau).pow(2).mean()
            forget_name = "L_M"
        else:
            raise RuntimeError(variant)
        incident_scores = model.decode(z_tilde, incident_edges)
        retain = (incident_scores - target_retain).pow(2).mean()
        energy = value.pow(2).sum(dim=1).mean()
        return {
            forget_name: forgetting,
            "L_retain": retain,
            "L_energy": energy,
            "total": forgetting + LAMBDA_RETAIN * retain + LAMBDA_ENERGY * energy,
        }
    return repaired, loss_terms
