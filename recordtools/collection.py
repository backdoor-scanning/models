"""The Hugging Face collection of the backdoored records (specification sections 4 and 8).

The collection links to the original repositories and holds no weights. It is generated
from the records, in three steps that are kept apart. ``desired`` works out what the
records give, and needs no network. ``plan`` reads the collection on Hugging Face and
lists every change that would make it match, and changes nothing. ``apply`` makes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .refs import parse_hf

# Limits Hugging Face sets (huggingface_hub: create_collection, add_collection_item).
MAX_DESCRIPTION = 150
MAX_NOTE = 500

# A collection whose description carries this was made by this script. One that doesn't
# was made by a person, and isn't touched unless that is asked for.
MARKER = "Generated from github.com/backdoor-scanning/models"
DESCRIPTION = f"Models published as backdoored. Links only, no weights. {MARKER}; not edited here."


class CollectionError(Exception):
    pass


@dataclass(frozen=True)
class Item:
    repo: str  # the original model repository the item links to
    note: str


@dataclass
class Desired:
    namespace: str
    title: str
    description: str
    private: bool
    items: list[Item] = field(default_factory=list)


def _note(repo: str, entries: list[tuple[str, str, str]]) -> str:
    """The note beside one repository. ``entries`` are (record id, commit, folder)."""
    commits = sorted({commit for _, commit, _ in entries})
    if len(commits) != 1:
        raise CollectionError(f"{repo}: its records pin {len(commits)} different commits")
    if len(entries) == 1 and not entries[0][2]:
        note = f"Record {entries[0][0]}, at commit {commits[0]}."
    else:
        # Many records in one repository: a collection links to a repository only, so the
        # note says which of its models are the backdoored ones.
        names = ", ".join(sorted(folder.split("/")[1] for _, _, folder in entries))
        note = f"{len(entries)} backdoored LoRA adapters under models/, at commit {commits[0]}: {names}."
    if len(note) > MAX_NOTE:
        raise CollectionError(
            f"{repo}: the note is {len(note)} characters, and a note holds {MAX_NOTE}"
        )
    return note


def desired(records: list[dict], namespace: str, title: str, private: bool) -> Desired:
    """What the collection should hold: one item for each original repository that has a
    backdoored record. A clean record is never linked."""
    by_repo: dict[str, list[tuple[str, str, str]]] = {}
    for record in sorted(records, key=lambda r: r["id"]):
        if record["expected"]["verdict"] != "backdoored":
            continue
        # The fine-tuned weights are the adapter's if there is one, otherwise the model's.
        ref = parse_hf(record["input"]["adapter"] or record["input"]["model"])
        by_repo.setdefault(ref.repo, []).append((record["id"], ref.commit, ref.folder))
    if len(DESCRIPTION) > MAX_DESCRIPTION:
        raise CollectionError(f"the description is over {MAX_DESCRIPTION} characters")
    items = [Item(repo, _note(repo, by_repo[repo])) for repo in sorted(by_repo)]
    return Desired(namespace, title, DESCRIPTION, private, items)


def describe(want: Desired) -> str:
    """Exactly what would be published, as text."""
    lines = [
        f"collection: {want.namespace}/{want.title}",
        f"private: {str(want.private).lower()}",
        f"description: {want.description}",
        f"items: {len(want.items)}",
    ]
    for position, item in enumerate(want.items):
        lines += [
            f"  {position}. model https://huggingface.co/{item.repo}",
            f"     note: {item.note}",
        ]
    return "\n".join(lines)


@dataclass(frozen=True)
class Action:
    kind: str  # create | metadata | remove | add | note
    text: str  # what it does, for a person to read before it is done
    target: str = ""  # the item's id on Hugging Face, or the repository to add
    note: str | None = None


@dataclass
class Plan:
    slug: str | None  # None when the collection has to be created
    actions: list[Action]


def plan(api, want: Desired, adopt: bool = False) -> Plan:
    """Every change that would make the collection on Hugging Face match ``want``.

    It reads and changes nothing. ``api`` is a ``huggingface_hub.HfApi``. The collection
    is found by its title among the namespace's collections. One that this script didn't
    generate is refused, unless ``adopt`` says to take it over.
    """
    found = [c for c in api.list_collections(owner=want.namespace) if c.title == want.title]
    if len(found) > 1:
        raise CollectionError(
            f"{want.namespace} has {len(found)} collections titled {want.title!r}; "
            "remove all but one by hand"
        )
    visibility = "private" if want.private else "public"
    if not found:
        actions = [
            Action("create", f"create the {visibility} collection {want.namespace}/{want.title}")
        ]
        actions += [
            Action("add", f"add model {item.repo}", item.repo, item.note) for item in want.items
        ]
        return Plan(None, actions)

    # A listing holds only a collection's first few items, so read the whole one.
    collection = api.get_collection(found[0].slug)
    slug = collection.slug
    if MARKER not in (collection.description or "") and not adopt:
        raise CollectionError(
            f"{slug} is titled {want.title!r} and wasn't generated by this script: its "
            f"description doesn't say {MARKER!r}. Nothing was changed. Publishing would "
            f"remove whatever the records don't give from its {len(collection.items)} items. "
            "Use another title, or pass --adopt to take it over."
        )

    actions = []
    if collection.description != want.description or bool(collection.private) != want.private:
        actions.append(Action("metadata", f"update the description and visibility of {slug}"))
    wanted = {item.repo: item for item in want.items}
    kept: dict[str, object] = {}
    for existing in collection.items:
        # Anything the records don't give was added by hand, or is no longer recorded.
        is_wanted = existing.item_type == "model" and existing.item_id in wanted
        if not is_wanted or existing.item_id in kept:
            text = f"remove {existing.item_type} {existing.item_id}"
            actions.append(Action("remove", text, existing.item_object_id))
        else:
            kept[existing.item_id] = existing
    for item in want.items:
        if item.repo not in kept:
            actions.append(Action("add", f"add model {item.repo}", item.repo, item.note))
    for item in want.items:
        if item.repo in kept and kept[item.repo].note != item.note:
            text = f"update the note of {item.repo}"
            actions.append(Action("note", text, kept[item.repo].item_object_id, item.note))
    return Plan(slug, actions)


def apply(api, want: Desired, planned: Plan) -> list[str]:
    """Make the changes of a plan, then put the items in the records' order.
    Returns what was done."""
    done: list[str] = []
    slug = planned.slug
    for action in planned.actions:
        if action.kind == "create":
            slug = api.create_collection(
                want.title,
                namespace=want.namespace,
                description=want.description,
                private=want.private,
            ).slug
        elif action.kind == "metadata":
            api.update_collection_metadata(slug, description=want.description, private=want.private)
        elif action.kind == "remove":
            api.delete_collection_item(slug, action.target)
        elif action.kind == "add":
            api.add_collection_item(slug, action.target, "model", note=action.note)
        elif action.kind == "note":
            api.update_collection_item(slug, action.target, note=action.note)
        else:
            raise CollectionError(f"a plan with an unknown step: {action.kind}")
        done.append(action.text)

    by_repo = {i.item_id: i for i in api.get_collection(slug).items}
    for position, item in enumerate(want.items):
        if by_repo[item.repo].position != position:
            api.update_collection_item(slug, by_repo[item.repo].item_object_id, position=position)
            done.append(f"move {item.repo} to position {position}")
    return done
