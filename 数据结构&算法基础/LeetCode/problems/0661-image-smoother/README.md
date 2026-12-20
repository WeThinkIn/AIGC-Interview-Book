# 661. 图片平滑器

[力扣中国站原题](https://leetcode.cn/problems/image-smoother/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/image-smoother/submissions/764151708/)已核对 203/203 个用例。运行时间 37 ms，击败 **100.00%**，内存 19.9 MB，击败 40.56%。 [查看同语言对比](../../官方判题.md)

对每个像素计算它和周围有效像素的平均值并向下取整。

## 纵向列和与横向滑窗分两步平滑

沿行方向维护最多三行的逐列和，在每一行内再维护最多三列的窗口和。遇到边界时按实际高度与宽度计算分母。

## 为什么成立

目标邻域恰是有效行与有效列的笛卡尔积。纵向先累加，再沿横向滑动，每个邻域元素都正好相加一次。

## Python 3 实现

```python
class Solution:
    def imageSmoother(self, img):
        m, n = len(img), len(img[0])
        columns = [0] * n
        ans = []
        for i in range(m):
            if i == 0:
                columns = img[0].copy()
            if i + 1 < m:
                columns = [x + y for x, y in zip(columns, img[i + 1])]
            if i >= 2:
                columns = [x - y for x, y in zip(columns, img[i - 2])]
            height = 1 + (i > 0) + (i + 1 < m)
            line = []
            total = columns[0]
            for j in range(n):
                if j + 1 < n:
                    total += columns[j + 1]
                if j >= 2:
                    total -= columns[j - 2]
                width = 1 + (j > 0) + (j + 1 < n)
                line.append(total // (height * width))
            ans.append(line)
        return ans
```

时间为 O(mn)，辅助空间为 O(n)，n 为列数，不计输出。

## 边界与验证

单行或单列时左右、上下邻居可能都不存在，不能简单把边界分母固定成四或六。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
