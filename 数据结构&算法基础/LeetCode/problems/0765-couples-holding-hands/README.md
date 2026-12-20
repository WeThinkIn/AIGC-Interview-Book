# 765. 情侣牵手

[力扣中国站原题](https://leetcode.cn/problems/couples-holding-hands/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

任意两人可以交换位置，求所有指定搭档相邻所需的最少交换次数。

## 固定每对座位的左边并交换右边

用编号异或一得到搭档，位置数组定位所需的人。从左往右处理每对座位，若右边坐错，就把正确搭档直接交换过来。

## 为什么成立

把每对搭档看作一个顶点，每对座位连接其上的两个顶点，图分解为若干环。交换一次最多多出一个环。当前交换恰好从非平凡环拆出一个已正确就座的自环，逐步达到这个下界。

## Python 3 实现

```python
class Solution:
    def minSwapsCouples(self, row):
        pos = [0] * len(row)
        for i, x in enumerate(row):
            pos[x] = i
        swaps = 0
        for i in range(0, len(row), 2):
            other = row[i] ^ 1
            j = pos[other]
            if j != i + 1:
                displaced = row[i + 1]
                row[i + 1], row[j] = other, displaced
                pos[other], pos[displaced] = i + 1, j
                swaps += 1
        return swaps
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同时更新两位被交换者的下标。算法直接调整原数组。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 深度优先搜索 · 广度优先搜索 · 并查集

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
