"""Fail-closed access control domain model for document and SQL retrieval."""
from dataclasses import dataclass
import datetime
import json
from pathlib import Path
import re
from typing import Any, Collection, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple, Union

UNRESTRICTED_DEPARTMENTS: FrozenSet[str] = frozenset({"", "general", "public"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_str_set(values: Collection[str]) -> FrozenSet[str]:
    return frozenset(str(v).strip().lower() for v in values if str(v).strip())


def validate_iso_date(value: Optional[str], *, field_name: str = "date") -> Optional[str]:
    """Validate an optional strict ISO YYYY-MM-DD date string."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if not _ISO_DATE_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {field_name} {value!r}; expected strict ISO YYYY-MM-DD.")
    try:
        parsed = datetime.date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} {value!r}; expected strict ISO YYYY-MM-DD.") from exc
    return parsed.isoformat()


def validate_date_window(
    effective_from: Optional[str],
    expires_at: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Validate optional effective_from and expires_at dates and enforce effective_from <= expires_at."""
    eff_from = validate_iso_date(effective_from, field_name="effective_from")
    eff_exp = validate_iso_date(expires_at, field_name="expires_at")
    if eff_from is not None and eff_exp is not None and eff_from > eff_exp:
        raise ValueError(f"Invalid validity window: effective_from ({eff_from}) is after expires_at ({eff_exp}).")
    return eff_from, eff_exp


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


@dataclass(frozen=True)
class TableRule:
    """Role and optional department requirement for accessing a SQL table."""

    roles: FrozenSet[str] = frozenset()
    departments: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "roles", _normalize_str_set(self.roles))
        object.__setattr__(self, "departments", _normalize_str_set(self.departments))

    def allows(self, access: AccessContext) -> bool:
        """Evaluate strict role match AND optional restricted-department match."""
        if not (self.roles & access.roles):
            return False
        if self.departments and not (self.departments & access.departments):
            return False
        return True


TableRuleSpec = Union[TableRule, Collection[str], Mapping[str, Any]]


def _parse_table_rule(spec: TableRuleSpec, *, label: str) -> TableRule:
    if isinstance(spec, TableRule):
        return spec
    if isinstance(spec, Mapping):
        raw_roles = spec.get("roles", ())
        raw_depts = spec.get("departments", ())
        if isinstance(raw_roles, (str, bytes)) or not isinstance(raw_roles, Collection):
            raise ValueError(f"roles for {label!r} must be a collection of strings.")
        if isinstance(raw_depts, (str, bytes)) or not isinstance(raw_depts, Collection):
            raise ValueError(f"departments for {label!r} must be a collection of strings.")
        return TableRule(roles=[str(r) for r in raw_roles], departments=[str(d) for d in raw_depts])
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Collection):
        raise ValueError(f"Rule for {label!r} must be a TableRule, mapping, or collection of roles.")
    return TableRule(roles=[str(r) for r in spec])


class TableAccessPolicy:
    """Fail-closed tenant-scoped RBAC policy mapping normalized SQL table names to TableRules."""

    def __init__(
        self,
        table_roles: Optional[Mapping[str, TableRuleSpec]] = None,
        *,
        default_roles: Collection[str] = (),
        tenant_id: str = "default",
        tenants: Optional[Mapping[str, Mapping[str, TableRuleSpec]]] = None,
        default_rules: Optional[Mapping[str, TableRuleSpec]] = None,
    ):
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            raise ValueError("tenant_id must be a non-empty string.")
        self.tenant_id: str = clean_tenant
        self.default_roles: FrozenSet[str] = _normalize_str_set(default_roles)
        default_rule = TableRule(roles=self.default_roles)

        self._tenant_tables: Dict[str, Dict[str, TableRule]] = {}
        self._tenant_defaults: Dict[str, TableRule] = {}

        if tenants is not None:
            for tid, tbl_map in tenants.items():
                norm_tid = str(tid or "").strip()
                if not norm_tid:
                    raise ValueError("Tenant IDs in TableAccessPolicy must be non-empty strings.")
                if not isinstance(tbl_map, Mapping):
                    raise ValueError(f"Table map for tenant {norm_tid!r} must be a mapping.")
                parsed_tables: Dict[str, TableRule] = {}
                tenant_default = default_rule
                for tbl, spec in tbl_map.items():
                    norm_tbl = str(tbl).strip().lower()
                    if not norm_tbl:
                        continue
                    if norm_tbl in {"_default", "default_roles"}:
                        tenant_default = _parse_table_rule(spec, label=f"{norm_tid}.{norm_tbl}")
                        continue
                    parsed_tables[norm_tbl] = _parse_table_rule(spec, label=f"{norm_tid}.{norm_tbl}")
                self._tenant_tables[norm_tid] = parsed_tables
                self._tenant_defaults[norm_tid] = tenant_default

        if table_roles is not None or tenants is None:
            parsed_single: Dict[str, TableRule] = {}
            for tbl, spec in (table_roles or {}).items():
                norm_tbl = str(tbl).strip().lower()
                if not norm_tbl:
                    continue
                parsed_single[norm_tbl] = _parse_table_rule(spec, label=norm_tbl)
            self._tenant_tables[self.tenant_id] = parsed_single
            self._tenant_defaults.setdefault(self.tenant_id, default_rule)

        if default_rules is not None:
            for tid, spec in default_rules.items():
                norm_tid = str(tid or "").strip()
                if not norm_tid:
                    raise ValueError("Tenant IDs in default_rules must be non-empty strings.")
                self._tenant_defaults[norm_tid] = _parse_table_rule(spec, label=f"{norm_tid}.default")

    @property
    def table_roles(self) -> Dict[str, FrozenSet[str]]:
        """Return role sets for the primary `tenant_id` (backward-compatible helper)."""
        rules = self._tenant_tables.get(self.tenant_id, {})
        return {tbl: rule.roles for tbl, rule in rules.items()}

    @property
    def tenants(self) -> Dict[str, Dict[str, TableRule]]:
        return {tid: dict(rules) for tid, rules in self._tenant_tables.items()}

    def allowed_tables_for(
        self,
        access: AccessContext,
        all_tables: Sequence[str],
    ) -> FrozenSet[str]:
        """Return the subset of `all_tables` visible to `access` under fail-closed tenant-scoped RBAC."""
        if not access.roles:
            return frozenset()
        if access.tenant_id not in self._tenant_tables:
            return frozenset()
        if access.is_admin:
            return frozenset(all_tables)

        tenant_rules = self._tenant_tables[access.tenant_id]
        fallback = self._tenant_defaults.get(access.tenant_id, TableRule())
        allowed = []
        for table in all_tables:
            rule = tenant_rules.get(table.strip().lower(), fallback)
            if rule.allows(access):
                allowed.append(table)
        return frozenset(allowed)

    @classmethod
    def from_json_file(cls, path: Path, *, tenant_id: Optional[str] = None) -> "TableAccessPolicy":
        """Load a single-tenant or multi-tenant table access policy from a JSON file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Table ACL policy file not found: {file_path}")
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Table ACL policy JSON must be an object.")

        default_roles = raw.get("default_roles", raw.get("_default", ()))
        if isinstance(default_roles, (str, bytes)) or not isinstance(default_roles, Collection):
            raise ValueError("default_roles must be a JSON list of strings.")

        if "tenants" in raw:
            if not isinstance(raw["tenants"], dict):
                raise ValueError("'tenants' in Table ACL policy JSON must be an object.")
            return cls(tenants=raw["tenants"], default_roles=[str(r) for r in default_roles])

        resolved_tenant = tenant_id if tenant_id is not None else raw.get("tenant_id", "default")
        if "tables" in raw and isinstance(raw["tables"], dict):
            table_map = raw["tables"]
        else:
            table_map = {
                k: v for k, v in raw.items() if k not in {"default_roles", "_default", "tenant_id"}
            }

        return cls(
            table_roles=table_map,
            default_roles=[str(r) for r in default_roles],
            tenant_id=str(resolved_tenant),
        )
