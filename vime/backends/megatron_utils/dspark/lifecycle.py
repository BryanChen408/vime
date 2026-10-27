"""Actor-owned draft snapshots; reference/old-policy switches never replace draft."""

from vime.utils.tensor_backper import TensorBackuper


def is_draft_parameter(name):
    return "draft_model" in name.split(".")


class DSparkTensorBackuper(TensorBackuper):
    """Keep one draft snapshot, alongside the existing per-tag policy backups."""

    def __init__(self, source_getter):
        super().__init__(source_getter)
        self.policy = TensorBackuper.create(
            lambda: ((n, p) for n, p in source_getter() if not is_draft_parameter(n)), single_tag=None
        )
        self.draft = TensorBackuper.create(
            lambda: ((n, p) for n, p in source_getter() if is_draft_parameter(n)), single_tag=None
        )

    @property
    def backup_tags(self):
        return self.policy.backup_tags

    def backup(self, tag):
        self.policy.backup(tag)
        if tag == "actor":
            self.draft.backup("actor")

    def get(self, tag):
        weights = self.policy.get(tag)
        if tag == "actor":
            return {**weights, **self.draft.get("actor")}
        return weights

    def restore(self, tag):
        self.policy.restore(tag)
        if tag == "actor":
            self.draft.restore("actor")

    def copy(self, *, src_tag, dst_tag):
        self.policy.copy(src_tag=src_tag, dst_tag=dst_tag)
