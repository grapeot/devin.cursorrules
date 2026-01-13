# Write Test Prompt

Follow these guidelines when writing minitest tests.

## Test Structure

```ruby
require 'test_helper'

class YourClassTest < ActiveSupport::TestCase
  # Use fixtures or setup as needed
  fixtures :users, :companies

  setup do
    @user = users(:one)
    @company = companies(:one)
  end

  test 'descriptive test name explaining behavior' do
    # Arrange
    input = build_input_data

    # Act
    result = YourClass.new(input).perform

    # Assert (empty line before assertions)
    assert result.success?
    assert_equal expected_value, result.data
  end
end
```

## Key Rules

1. **Empty line before assertions** (Minitest/EmptyLineBeforeAssertionMethods)
2. **Group related assertions together** without blank lines between them
3. **Use `CustomLogger.logger`** not `puts` or `Rails.logger`
4. **Use `FeatureToggle`** not direct `Flipper` calls

## Assertion Style

```ruby
# Good - grouped assertions with newline before first
result = perform_action

assert result.success?
assert_equal 'expected', result.message
assert_equal 3, result.count

# Bad - newlines between related assertions
result = perform_action

assert result.success?

assert_equal 'expected', result.message

assert_equal 3, result.count
```

## Mocking and Stubbing

```ruby
# Use mocha for mocking
def test_external_service_call
  ExternalService.expects(:call)
                 .with(param: 'value')
                 .returns(mock_response)

  result = YourClass.perform

  assert result.success?
end
```

## Testing Callbacks and Side Effects

```ruby
def test_callback_behavior
  item = items(:video)

  assert_difference 'Video.count', 1 do
    item.update!(document: 'new-uuid.mp4')
  end
end
```

## Feature Toggle Testing

```ruby
setup do
  # Register groups manually in tests
  FeatureToggle.register(:test_group) { |actor| actor.admin? }
rescue Flipper::DuplicateGroup
  # Already registered
end

test 'feature enabled behavior' do
  FeatureToggle.enable(:my_feature)

  result = perform_action

  assert_equal 'new behavior', result
ensure
  FeatureToggle.disable(:my_feature)
end
```

## Running Tests

```bash
# Single test file
rails test test/models/item_test.rb

# Single test method
rails test test/models/item_test.rb --name test_method_name

# With verbose output
rails test test/models/item_test.rb -v
```

## Before Submitting

1. Run RuboCop on test file: `bundle exec rubocop test/path/to/test.rb`
2. Ensure all tests pass
3. Check for any skipped tests that should be enabled
