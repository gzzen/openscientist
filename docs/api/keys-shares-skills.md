# API Keys, Shares & Skills API

All endpoints require `Authorization: Bearer <name:secret>`.

---

## API Keys

Prefix: `/api/v1/keys`

### Create an API Key

`POST /api/v1/keys` → `201 Created` (max 10 keys per user; `key` is returned once)

```bash
curl -X POST "$OPENSCIENTIST_URL/keys" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "ci-runner"}'
```

```json
{
  "id": "b1a9c2d0-...",
  "name": "ci-runner",
  "created_at": "2026-12-09T08:00:00Z",
  "last_used_at": null,
  "is_active": true,
  "key": "ci-runner:9f8e7d6c..."
}
```

### List API Keys

`GET /api/v1/keys`

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" "$OPENSCIENTIST_URL/keys"
```

### Revoke an API Key

`DELETE /api/v1/keys/{key_id}` → `204 No Content`

```bash
curl -X DELETE -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/keys/$KEY_ID"
```

---

## Job Shares

Prefix: `/api/v1/shares`

### Look Up a User by Exact Email

`GET /api/v1/shares/lookup?email=colleague@example.com`

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/shares/lookup?email=colleague@example.com"
```

```json
{
  "target": {
    "id": "550e8400-...",
    "name": "Colleague"
  }
}
```

### Share a Job (Owner Only)

`POST /api/v1/shares` → `201 Created` (`permission_level`: `"view"` or `"edit"`)

```bash
curl -X POST "$OPENSCIENTIST_URL/shares" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "01933e34-8f6e-7890-abcd-ef1234567890",
    "shared_with_email": "colleague@example.com",
    "permission_level": "view"
  }'
```

### List Shares for a Job (Owner Only)

`GET /api/v1/shares/job/{job_id}`

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/shares/job/$JOB_ID"
```

### Revoke a Share (Owner Only)

`DELETE /api/v1/shares/{share_id}` → `204 No Content`

```bash
curl -X DELETE -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/shares/$SHARE_ID"
```

---

## Skills & Skill Sources

Prefix: `/api/v1/skills`

### List & Search Skills

`GET /api/v1/skills`

Query parameters: `category`, `search` (full-text), `tags` (repeatable), `offset` (default `0`), `limit` (default `50`, max `100`).

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/skills?category=genomics&search=deseq2&limit=20"
```

### List Skill Categories

`GET /api/v1/skills/categories`

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/skills/categories"
```

### Get Skill by ID or Category/Slug

- `GET /api/v1/skills/{skill_id}`
- `GET /api/v1/skills/by-slug/{category}/{slug}`

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/skills/by-slug/genomics/differential-expression"
```

### Manage Skill Sources (Admin Only)

| Method & Path | Description |
| --- | --- |
| `GET /api/v1/skills/sources` | List configured GitHub/local skill sources |
| `POST /api/v1/skills/sources` | Register a new skill source (`201 Created`) |
| `POST /api/v1/skills/sources/{source_id}/sync` | Trigger immediate sync |
| `DELETE /api/v1/skills/sources/{source_id}` | Delete a skill source (`204 No Content`) |

```bash
curl -X POST "$OPENSCIENTIST_URL/skills/sources" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "lab-skills",
    "source_type": "github",
    "url": "https://github.com/example-org/openscientist-skills",
    "branch": "main",
    "skills_path": "skills"
  }'
```
