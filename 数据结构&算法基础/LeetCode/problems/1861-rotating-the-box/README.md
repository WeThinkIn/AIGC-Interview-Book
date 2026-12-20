# 1861. 旋转盒子

[力扣中国站原题](https://leetcode.cn/problems/rotating-the-box/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将带有石块和固定障碍的盒子顺时针旋转九十度，求石块受重力下落后的布局。

## 沿原行向右堆石头并写到旋转后的列

旋转后的向下对应原图的向右。逐行从右向左扫描，用指针记录可放石块的最右空位。遇障碍时写回固定位置并重置空位。

## 为什么成立

每个障碍分隔的区间中，石头下落后一定紧靠底端连续排列。倒序处理时每颗石头都占据当前段最靠右的可用位置，再映射到新矩阵即为下落结果。

## Python 3 实现

```python
class Solution:
    def rotateTheBox(self, boxGrid):
        m, n = len(boxGrid), len(boxGrid[0])
        out = [["."] * m for _ in range(n)]
        for i, row in enumerate(boxGrid):
            end = n - 1
            for j in range(n - 1, -1, -1):
                if row[j] == "*":
                    out[j][m - 1 - i] = "*"
                    end = j - 1
                elif row[j] == "#":
                    out[end][m - 1 - i] = "#"
                    end -= 1
        return out
```

时间为 O(mn)，辅助空间为 O(1)，不计输出。

## 边界与验证

非正方形矩阵旋转后行列数量互换。空格保持默认值，障碍不能移动。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
