class Solution:
    def digArtifacts(self, n, artifacts, dig):
        dug = {(r, c) for r, c in dig}
        return sum(
            all(
                (r, c) in dug
                for r in range(top, bottom + 1)
                for c in range(left, right + 1)
            )
            for top, left, bottom, right in artifacts
        )
