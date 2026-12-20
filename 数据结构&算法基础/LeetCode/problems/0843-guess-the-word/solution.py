class Solution:
    def findSecretWord(self, words, master):
        n = len(words)
        matches = [[0] * n for _ in words]
        for i, w in enumerate(words):
            matches[i][i] = 6
            for j in range(i):
                matches[i][j] = matches[j][i] = sum(a == b for a, b in zip(w, words[j]))
        live = list(range(n))
        tried = set()
        while live:
            if len(live) <= 2:
                selected = live[0]
            else:
                best = (len(live) + 1, True)
                eligible = set(live)
                for i, row in enumerate(matches):
                    if i in tried:
                        continue
                    sizes = [0] * 7
                    for j in live:
                        sizes[row[j]] += 1
                    cost = (max(sizes), i not in eligible)
                    if cost < best:
                        best, selected = cost, i
            score = master.guess(words[selected])
            if score in (-1, 6):
                return
            tried.add(selected)
            live = [j for j in live if matches[selected][j] == score]
