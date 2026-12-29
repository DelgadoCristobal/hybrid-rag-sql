"""Fail-closed access control domain model for document and SQL retrieval."""
from dataclasses import dataclass
import datetime
import json
from pathlib import Path
from typing import Collection, Dict, FrozenSet, Mapping, Optional, Sequence

UNRESTRICTED_DEPARTMENTS: FrozenSet[str] = frozenset({"", "general", "public"})


def _normalize_str_set(values: Collection[str]) -> FrozenSet[str]:
    return frozenset(str(v).strip().lower() for v in values if str(v).strip())


def validate_iso_date(value: Optional[str], *, field_name: str = "date") -> Optional[str]:
    """Validate an optional ISO YYYY-MM-DD date string."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    try:
        parsed = datetime.date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} {value!r}; expected ISO YYYY-MM-DD.") from exc
    return parsed.isoformat()


@dataclass(frozen=True)
class AccessContext:
    """Immutable caller identity and effective date for fail-closed retrieval filtering."""

    tenant_id: str = "default"
    roles: FrozenSet[str] = frozenset({"public"})
    departments: FrozenSet[str] = frozenset({"general"})
    as_of: Optional[str] = None

    def __post_init__(self) -> None:
        tenant = str(self.tenant_id or "").strip()
        if not tenant:
            raise ValueError("tenant_id must be a non-empty string.")
        object.__setattr__(self, "tenant_id", tenant)
        object.__setattr__(self, "roles", _normalize_str_set(self.roles))
        object.__setattr__(self, "departments", _normalize_str_set(self.departments))
        object.__setattr__(self, "as_of", validate_iso_date(self.as_of, field_name="as_of"))

    def effective_date(self) -> str:
        """Return the ISO YYYY-MM-DD evaluation date (defaults to today)."""
        if self.as_of is not None:
            return self.as_of
        return datetime.date.today().isoformat()

    @property
    def is_admin(self) -> bool:
        """Return True when caller holds the tenant-scoped 'admin' role."""
        return "admin" in self.roles

    @classmethod
    def default(cls) -> "AccessContext":
        """Return the default demo access context."""
        return cls(
            tenant_id="default",
            roles=frozenset({"public"}),
            departments=frozenset({"general"}),
        )

    @classmethod
    def admin(cls, tenant_id: str = "default", *, as_of: Optional[str] = None) -> "AccessContext":
        """Return a tenant-scoped admin context."""
        return cls(
            tenant_id=tenant_id,
            roles=frozenset({"admin"}),
            departments=frozenset({"general"}),
            as_of=as_of,
        )

    def can_access_chunk(
        self,
        *,
        tenant_id: str,
        roles: Collection[str],
        department: str = "general",
        effective_from: Optional[str] = None,
        expires_at: Optional[str] = None,
    ) -> bool:
        """Evaluate the exact fail-closed visibility rule for a single document chunk."""
        if tenant_id != self.tenant_id:
            return False

        as_of = self.effective_date()
        if effective_from is not None and effective_from > as_of:
            return False
        if expires_at is not None and expires_at < as_of:
            return False

        if not self.roles:
            return False

        if self.is_admin:
            return True

        chunk_roles = _normalize_str_set(roles)
        if not (chunk_roles & self.roles):
            return False

        norm_dept = str(department or "").strip().lower()
        if norm_dept not in UNRESTRICTED_DEPARTMENTS and norm_dept not in self.departments:
            return False

        return True


class TableAccessPolicy:
    """Fail-closed RBAC policy mapping normalized SQL table names to permitted roles/departments."""

    def __init__(
        self,
        table_roles: Optional[Mapping[str, Collection[str]]] = None,
        *,
        default_roles: Collection[str] = (),
    ):
        self._table_roles: Dict[str, FrozenSet[str]] = {
            str(table).strip().lower(): _normalize_str_set(roles)
            for table, roles in (table_roles or {}).items()
            if str(table).strip()
        }
        self.default_roles: FrozenSet[str] = _normalize_str_set(default_roles)

    @property
    def table_roles(self) -> Dict[str, FrozenSet[str]]:
        return dict(self._table_roles)

    def allowed_tables_for(
        self,
        access: AccessContext,
        all_tables: Sequence[str],
    ) -> FrozenSet[str]:
        """Return the subset of `all_tables` visible to `access` under fail-closed RBAC."""
        if not access.roles:
            return frozenset()
        if access.is_admin:
            return frozenset(all_tables)

        principals = access.roles | access.departments
        allowed = []
        for table in all_tables:
            required = self._table_roles.get(table.strip().lower(), self.default_roles)
            if required & principals:
                allowed.append(table)
        return frozenset(allowed)

    @classmethod
    def from_json_file(cls, path: Path) -> "TableAccessPolicy":
        """Load a table access policy from a JSON file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Table ACL policy file not found: {file_path}")
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Table ACL policy JSON must be an object.")

        if "tables" in raw and isinstance(raw["tables"], dict):
            table_map = raw["tables"]
            default_roles = raw.get("default_roles", ())
        else:
            default_roles = raw.get("default_roles", raw.get("_default", ()))
            table_map = {k: v for k, v in raw.items() if k not in {"default_roles", "_default"}}

        parsed: Dict[str, Collection[str]] = {}
        for tbl, roles in table_map.items():
            if not isinstance(roles, list):
                raise ValueError(f"Roles for table {tbl!r} must be a JSON list of strings.")
            parsed[tbl] = [str(r) for r in roles]

        if not isinstance(default_roles, (list, tuple, set, frozenset)):
            raise ValueError("default_roles must be a JSON list of strings.")
        return cls(parsed, default_roles=[str(r) for r in default_roles])
