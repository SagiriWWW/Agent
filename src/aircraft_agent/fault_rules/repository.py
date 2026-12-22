"""Immutable definitions and serialized activation events (local filesystem)."""
from aircraft_agent.common import file_locks as fcntl
import json
from pathlib import Path
from aircraft_agent.knowledge.ingestion import canonical,write_once,digest
from .models import RuleDefinition


class Repository:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)

    def register(self,raw):
        rule=RuleDefinition.model_validate(raw)
        definition=rule.model_dump()
        if rule.enabled:raise ValueError('register disabled; activate explicitly')
        content=canonical(definition)
        write_once(self.root/'revisions'/rule.rule_id/(rule.version+'.json'),content)
        return dict(rule_id=rule.rule_id,version=rule.version,definition_sha256=digest(content))

    def get(self,rid,version):
        # Resolve inside the revision tree before reading user-supplied refs.
        path=(self.root/'revisions'/rid/(version+'.json')).resolve()
        if not path.is_relative_to((self.root/'revisions').resolve()):raise ValueError('unsafe revision')
        raw=json.loads(path.read_text());rule=RuleDefinition.model_validate(raw)
        if rule.rule_id!=rid or rule.version!=version:raise ValueError('revision identity mismatch')
        return rule.model_dump()

    def events(self):
        return [json.loads(p.read_text()) for p in sorted((self.root/'events').glob('*.json'))]

    def activate(self,rid,version,enabled,reason):
        self.get(rid,version)
        if not reason.strip():raise ValueError('activation reason required')
        with (self.root/'activation.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            events=self.events();event=dict(event_id=len(events)+1,rule_id=rid,version=version,enabled=enabled,reason=reason)
            write_once(self.root/'events'/f'{event["event_id"]:012d}.json',canonical(event))
            return event

    def active(self):
        active={}
        for event in self.events():
            if event['enabled']:active[event['rule_id']]=event
            elif active.get(event['rule_id'],{}).get('version')==event['version']:active.pop(event['rule_id'],None)
        return active

    def refs(self):
        return [(p.parent.name,p.stem) for p in sorted((self.root/'revisions').glob('*/*.json'))]
