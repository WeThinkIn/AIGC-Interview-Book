# 1051. 高度检查器

[力扣中国站原题](https://leetcode.cn/problems/height-checker/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

统计当前身高序列与非递减排列相比，有多少个位置上的身高不一致。

## 按频次生成理想身高序列

利用身高不超过一百的条件计数，依次取出仍有剩余的最小身高，与当前位置的身高比较。

## 为什么成立

取走最小剩余元素正好按排序顺序生成目标序列，每个位置的相等性独立决定是否计入。

## Python 3 实现

```python
class Solution:
    def heightChecker(self, heights):
        counts = [0] * 101
        for x in heights:
            counts[x] += 1
        wrong = 0
        v = 1
        for x in heights:
            while not counts[v]:
                v += 1
            wrong += x != v
            counts[v] -= 1
        return wrong
```

时间为 O(n+U)，辅助空间为 O(U)，U=100。

## 边界与验证

相同身高无法区分个体，只比较数值。频次指针在整个过程中单向移动。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 冒泡排序 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
