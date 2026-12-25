"""One optional Euler comparison. C=3 must reflect both y walls in DG and FV."""


def channel_case(Case):
    class SlipChannel(Case):
        def period(self, d):
            return d == 2

    # Isolate the effect of transverse confinement relative to B2.
    return SlipChannel("G1", 1.5, 0.0, 0.16)
