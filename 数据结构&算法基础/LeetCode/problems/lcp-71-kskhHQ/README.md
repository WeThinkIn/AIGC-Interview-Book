# LCP 71. 集水器

[力扣中国站原题](https://leetcode.cn/problems/kskhHQ/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

带有斜隔板的容器先浸入水中，再竖直取出。密闭空间无法进水，能沿低处流到外界的水会排出，求最终存水量。

## 从底部逐行连通，分开判断能否排水与能否进水

把每格拆成靠上边与靠下边的两个半格，没有隔板时将它们连在一起。自底向上逐行加入连通关系，外界只连两侧和底部。当前行接不到外界的半格先记为候选。全部行处理后再连通上边界。

## 为什么成立

水能沿不高于当前行上缘的通道排出时，本行对应半格无法存水。斜板只在整格顶点与边界相交，所以按行判断即可。最后把顶边也接到外界，只有此时连到外界的候选半格在浸泡时真的进过水。

## Python 3 实现

```python
class Solution:
    def reservoir(self, shape):
        h, w = len(shape), len(shape[0])
        outside = h * w * 2
        parent = list(range(outside + 1))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(i, j):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)

        trapped = []
        for i in range(h - 1, -1, -1):
            start = 2 * i * w
            right = outside
            for j, ch in enumerate(shape[i]):
                top = start + 2 * j
                bottom = top + 1
                if ch == ".":
                    join(top, bottom)
                join(bottom, top + 2 * w if i + 1 < h else outside)
                join(right, bottom if ch == "l" else top)
                right = top if ch == "l" else bottom
            join(right, outside)
            leak = find(outside)
            trapped.extend(p for p in range(start, start + 2 * w) if find(p) != leak)
        for j in range(w):
            join(2 * j, outside)
        leak = find(outside)
        return sum(find(i) == leak for i in trapped)
```

时间为 O(hw log(hw)) 上界，辅助空间为 O(hw)。

## 边界与验证

每个半格的蓄水量是 1。左上至右下的隔板将上边和右边连在一起，另一侧连通左边和下边。

本地通过 4 组公开输入和 849 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
