# WC3 unit recognition

Recognition of Warcraft III units in images, built by transfer learning on a pretrained vision transformer.

## Game

**Race**:
One of the four playable factions: Human, Orc, Night Elf, Undead.
_Avoid_: Faction, side

**Unit type**:
A specific kind of unit that a player can control, including heroes, summoned units and neutral heroes.
Named `<code>_<unit>`, e.g. `OR_grunt`. Codes: `HU` Human, `OR` Orc, `NE` Night Elf, `UD` Undead, `NU` neutral. `creep`, `critter` and `unknown` are labels, not Unit types.
_Avoid_: Class, unit (when the kind is meant)

**Tier**:
The tech level at which a Unit type becomes available. Tier 1 Unit types need no main-building upgrade.

**Engagement decision**:
Whether the player should fight or retreat, given a game screenshot.
_Avoid_: Verdict, call

## Model

**Backbone**:
The pretrained vision transformer that turns an image into a feature vector.
_Avoid_: Encoder, base model

**Head**:
The trainable layer that maps the Backbone's feature vector to one score per Unit type.
_Avoid_: Classifier, last layer
