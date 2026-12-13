"""Per-rollout JSON caches for append-only teacher transcripts."""
import json


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


class TeacherHistory(list):
    """Once measured or transmitted, messages and their nested fields must not change."""

    def __init__(self, messages):
        super().__init__(messages)
        self._measured = self._chars = 0
        self._encoded = []

    def character_count(self):
        # The historical limit includes default JSON spaces, unlike the wire format.
        for message in self[self._measured:]:
            self._chars += len(json.dumps(message, ensure_ascii=False))
            self._measured += 1
        return self._chars

    def payload(self, options):
        # Only encode the new suffix. Join the cached bytes into the same sorted
        # JSON object as compact(dict(options, messages=self)), without re-escaping.
        for message in self[len(self._encoded):]:
            self._encoded.append(compact(message))
        parts = [b'{']
        for key in sorted((*options, 'messages')):
            if len(parts) > 1:
                parts.append(b',')
            parts.extend((compact(key), b':'))
            if key == 'messages':
                parts.append(b'[')
                for i, encoded in enumerate(self._encoded):
                    if i:
                        parts.append(b',')
                    parts.append(encoded)
                parts.append(b']')
            else:
                parts.append(compact(options[key]))
        parts.append(b'}')
        return b''.join(parts)
