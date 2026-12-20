from functools import cache


class Solution:
    def composeCube(self, shapes):
        n = len(shapes[0])
        z = n - 1
        if (
            sum(row.count("1") for shape in shapes for row in shape)
            != n**3 - (n - 2) ** 3
        ):
            return False

        def bit(face, i, j):
            x, y, w = (
                (0, i, j),
                (i, 0, j),
                (i, j, 0),
                (i, z, j),
                (i, j, z),
                (z, i, j),
            )[face]
            return 1 << ((x * n + y) * n + w)

        def options(face, shape):
            pts = [
                (i, j)
                for i, row in enumerate(shape)
                for j, value in enumerate(row)
                if value == "1"
            ]
            values = set()
            for _ in range(4):
                values.add(sum(bit(face, i, j) for i, j in pts))
                values.add(sum(bit(face, i, z - j) for i, j in pts))
                pts = [(j, z - i) for i, j in pts]
            return tuple(values)

        choices = [[options(f, shape) for shape in shapes] for f in range(6)]
        mandatory = []
        for f in range(6):
            fixed = sum(bit(f, i, j) for i in range(n) for j in range(n))
            later = 0
            for g in range(f + 1, 6):
                for i in range(n):
                    for j in range(n):
                        later |= bit(g, i, j)
            mandatory.append(fixed & ~later)

        @cache
        def search(free, covered):
            if not free:
                return True
            f = 6 - free.bit_count()
            required = mandatory[f] & ~covered
            rest = free
            while rest:
                k = rest & -rest
                rest -= k
                for mask in choices[f][k.bit_length() - 1]:
                    if (
                        not mask & covered
                        and mask & required == required
                        and search(free ^ k, covered | mask)
                    ):
                        return True
            return False

        return search(62, choices[0][0][0])
