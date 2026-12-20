from bisect import bisect_left


class Solution:
    def closestRoom(self, rooms, queries):
        a = sorted(rooms)
        ids = [p for p, _ in a]
        n = len(ids)
        size = 1 << (n - 1).bit_length()
        tree = [0] * (size * 2)
        for i, (_, v) in enumerate(a):
            tree[size + i] = v
        for i in range(size - 1, 0, -1):
            tree[i] = max(tree[i * 2], tree[i * 2 + 1])

        def search(i, need, step):
            j = size + i
            limit = 2 * size if step == 1 else size - 1
            while j and j != limit:
                if j == 1 or j % 2 == (step == 1):
                    if tree[j] >= need:
                        while j < size:
                            j = 2 * j + (step == -1)
                            if tree[j] < need:
                                j += step
                        return ids[j - size]
                    j += step
                j //= 2
                limit //= 2
            return None

        out = []
        for target, need in queries:
            i = bisect_left(ids, target)
            left = search(i - 1, need, -1) if i else None
            right = search(i, need, 1) if i < n else None
            if left is None:
                out.append(right if right is not None else -1)
            elif right is None or target - left <= right - target:
                out.append(left)
            else:
                out.append(right)
        return out
