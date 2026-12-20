class Solution:
    def ringGame(self, challenge):
        largest = max(challenge)
        p = challenge.index(largest)
        # 一旦能够挑战最大值，后续就可沿环走完。
        line = challenge[p + 1 :] + challenge[:p]
        n = len(line)

        def possible(initial):
            if initial >= largest:
                return True
            completed = {}
            i = 0
            while i < n:
                if line[i] > initial:
                    i += 1
                    continue
                l = r = i
                score = initial
                while True:
                    while r < n and line[r] <= score:
                        score |= line[r]
                        r += 1
                    if score >= largest:
                        return True
                    if l == 0 or line[l - 1] > score:
                        break
                    if l in completed:
                        l, old = completed[l]
                        score |= old
                    else:
                        l -= 1
                        score |= line[l]
                completed[r] = l, score
                i = r + 1
            return False

        answer = (1 << largest.bit_length()) - 1
        for bit in range(largest.bit_length() - 1, -1, -1):
            trial = answer ^ (1 << bit)
            if possible(trial):
                answer = trial
        return answer
