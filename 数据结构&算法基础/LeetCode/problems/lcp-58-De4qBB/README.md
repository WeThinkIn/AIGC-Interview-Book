# LCP 58. 积木拼接

[力扣中国站原题](https://leetcode.cn/problems/De4qBB/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

六片积木可以翻面和旋转，每片各占立方体的一面，判断它们能否无遗漏、无重叠地拼成空心立方体。

## 把六个面的边角嵌到共同的立体坐标中

计算积木总体积，再把每片的八种朝向映射为立方体表面的位集合。固定第一片的位置和朝向，递归摆放其余五个面。每放一片，检查已放积木的重叠，以及以后再也无法覆盖的缺口。

## 为什么成立

整体旋转和镜像可以把任何可行拼法中的第一片变成指定姿态。剩余枚举涵盖每片的所有可能朝向。位集合不相交保证不重叠，总体积等于外壳体积又保证完全覆盖。S 为缓存的搜索状态数，w 为字长。

## Python 3 实现

```python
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
```

时间为 O(5!·8⁵·n³/w + n²·n³/w) 上界，辅助空间为 O(S·n³/w + n²) 字。

## 边界与验证

角点同时属于三个面。检查缺口时要等最后一个可能覆盖它的面确定，过早要求它被某两个面之一覆盖会错删可行方案。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
