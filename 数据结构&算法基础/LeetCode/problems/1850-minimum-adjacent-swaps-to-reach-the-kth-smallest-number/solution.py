class Solution:
    def getMinSwaps(self, num, k):
        a = list(num)
        n = len(a)
        for _ in range(k):
            i = n - 2
            while a[i] >= a[i + 1]:
                i -= 1
            j = n - 1
            while a[j] <= a[i]:
                j -= 1
            a[i], a[j] = a[j], a[i]
            a[i + 1 :] = reversed(a[i + 1 :])
        pos = [[] for _ in range(10)]
        for i in range(n - 1, -1, -1):
            pos[int(num[i])].append(i + 1)
        tree = [0] * (n + 1)
        ans = 0
        for c in a:
            p = pos[int(c)].pop()
            ans += p - 1
            j = p
            while j:
                ans -= tree[j]
                j -= j & -j
            while p <= n:
                tree[p] += 1
                p += p & -p
        return ans
