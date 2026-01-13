# Commit, Push, and PR Workflow

Follow this workflow when ready to commit and create a PR.

## Pre-commit Checklist

1. **Run RuboCop on changed files only**:
   ```bash
   bundle exec rubocop -a path/to/changed/files.rb
   ```

2. **Run tests for affected code**:
   ```bash
   rails test test/path/to/test.rb
   ```

3. **Check for debugging code**:
   - Remove any `binding.pry`, `debugger`, or `puts` statements
   - Remove any `console.log` statements in JavaScript

4. **Review changes**:
   ```bash
   git diff --staged
   git diff
   ```

## Commit Message Format

- Include Jira ticket reference: `[LA-XXXXX]`
- Keep subject line under 50 characters if possible
- Use imperative mood ("Add feature" not "Added feature")

Example:
```
[LA-12345] Add guard for video copying race condition
```

For multiline commits, write to a temp file (Cursor limitation):
```bash
echo "Your commit message" > commit_msg.txt
git commit -F commit_msg.txt
rm commit_msg.txt
```

## PR Creation

Use your project's PR template:

```markdown
## Jira

[LA-XXXXX](https://learnamp.atlassian.net/browse/LA-XXXXX)

## What

[Brief description of changes]

## Why

[Context and motivation for the changes]

## Screenshots

[If UI changes, add screenshots]

## Acceptance Criteria / Scenarios

- [ ] [Paste A/C here]

## Anything Else

[Additional context if needed]
```

## Final Steps

1. Stage all changes: `git add -A`
2. Commit with proper message
3. Push to remote: `git push -u origin branch-name`
4. Create PR with `gh pr create` or GitHub UI
5. Add PR title with Jira ticket prefix
