# gec-tagger

Grammatical error correction as sequence tagging: a pretrained encoder with two
light heads that predict, per token, an edit tag (`$KEEP`, `$DELETE`,
`$REPLACE_*`, `$APPEND_*`, `$TRANSFORM_*`) and a correct/incorrect signal. Tags
are applied repeatedly until the sentence stops changing.

## License

Released under the MIT license. See [LICENSE](LICENSE).
