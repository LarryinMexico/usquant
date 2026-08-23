"""Measurement tools: what a factor is worth, and whether that survives.

Separate from `usquant.model` on purpose. `model` decides what a fold trains
on and must never see outside its training window; `research` looks at the
whole sample deliberately, to answer "is there anything here at all". Mixing
the two is how the previous project selected factor signs on the test set.

Nothing in this package may be imported by `usquant.model`,
`usquant.portfolio` or `usquant.backtest`.
"""
