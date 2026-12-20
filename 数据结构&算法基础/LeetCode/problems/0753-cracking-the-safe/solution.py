class Solution:
    def crackSafe(self, n, k):
        nodes = k ** (n - 1)
        next_label = [0] * nodes
        stack = [(0, "")]
        out = []
        while stack:
            u, label = stack[-1]
            if next_label[u] < k:
                d = next_label[u]
                next_label[u] += 1
                stack.append(((u * k + d) % nodes, str(d)))
            else:
                stack.pop()
                out.append(label)
        return "0" * (n - 1) + "".join(reversed(out))
