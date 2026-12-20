class Solution:
    def bagOfTokensScore(self, tokens, power):
        tokens.sort()
        i, j = 0, len(tokens) - 1
        score = 0
        while i <= j:
            if tokens[i] <= power:
                power -= tokens[i]
                score += 1
                i += 1
            elif score and i < j:
                power += tokens[j]
                score -= 1
                j -= 1
            else:
                break
        return score
