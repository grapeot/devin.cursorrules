# Add Feature Toggle Prompt

Follow this workflow when adding a new feature toggle.

## Planning

1. **Choose toggle type**:
   - `boolean` - Simple on/off (most common)
   - `percentage` - Gradual rollout (X% of users)
   - `group` - Target specific user groups

2. **Name the toggle**:
   - Use snake_case
   - Be descriptive: `new_video_player` not `nvp`
   - Include context if needed: `admin_new_video_player`

## Implementation

### 1. Register the Toggle (if using groups)

```ruby
# config/initializers/feature_toggles.rb
FeatureToggle.register(:my_feature_group) do |actor|
  actor.respond_to?(:company) && actor.company&.enterprise?
end
```

### 2. Add the Check

```ruby
# In model/controller/service
if FeatureToggle.enabled?(:my_feature, user)
  # New behavior
else
  # Existing behavior
end
```

### 3. Add Tests

```ruby
# test/models/my_model_test.rb
test 'new behavior when feature enabled' do
  FeatureToggle.enable(:my_feature)

  result = MyModel.perform_action

  assert_equal 'new behavior', result
ensure
  FeatureToggle.disable(:my_feature)
end

test 'existing behavior when feature disabled' do
  FeatureToggle.disable(:my_feature)

  result = MyModel.perform_action

  assert_equal 'existing behavior', result
end
```

## Common Patterns

### Company-Level Toggle
```ruby
if FeatureToggle.enabled?(:feature, current_user.company)
  # New feature for this company
end
```

### User-Level Toggle
```ruby
if FeatureToggle.enabled?(:feature, current_user)
  # New feature for this user
end
```

### Gradual Rollout
```ruby
# Enable for 10% of users
FeatureToggle.enable_percentage_of_actors(:feature, 10)
```

## Important Notes

- **Never use `Flipper` directly** - always use `FeatureToggle` wrapper
- **Test both paths** - enabled and disabled
- **Clean up after rollout** - remove toggle code once fully rolled out
- **Document in Jira** - note which toggles are active for a feature

## Enabling in Production

```ruby
# Via Rails console
FeatureToggle.enable(:my_feature)  # Enable for all
FeatureToggle.enable(:my_feature, Company.find(123))  # Specific company
FeatureToggle.enable_group(:my_feature, :beta_users)  # Group
```
