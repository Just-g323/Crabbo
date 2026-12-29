## Three ways to sort

Rust has **two** kinds of sorting. The *stable* one keeps equal items in order, and `sort_unstable` is faster because it doesn't have to. This line is long on purpose, so that it wraps.

1. **Stable:** `sort()`, which is what you want most of the time
2. **Unstable:** faster, uses no extra memory
   - good for numbers
   - also good for plain text that is so long that it has to wrap to a second line inside the list

```rust
let mut fruits = vec!["pear", "apple", "fig"];
fruits.sort();
```

| Way | Extra memory | Speed |
|---|---|---|
| `sort` | half the list | good |
| `sort_unstable` | **none** | best |

> Measure before you choose. See [the documentation](https://doc.rust-lang.org/std/).
