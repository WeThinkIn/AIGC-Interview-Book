# 2094. 找出 3 位偶数

[力扣中国站原题](https://leetcode.cn/problems/finding-3-digit-even-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

用数组中三个不同位置的数字组成三位偶数，返回去重后的升序结果。

## 按数位升序枚举并扣除已用数字频次

先统计每种数码个数。百位从一开始，十位从零开始，每选择一位就扣掉一份，最后检查偶数个位是否仍有库存。

## 为什么成立

频次约束等价于能选到不同下标，百位和个位范围分别保证三位数与偶数要求。每种数码组合只走一遍，顺序枚举自然升序。

## Python 3 实现

```python
class Solution:
    def findEvenNumbers(self, digits):
        freq = [0] * 10
        for x in digits:
            freq[x] += 1
        ans = []
        for i in range(1, 10):
            if not freq[i]:
                continue
            freq[i] -= 1
            for j in range(10):
                if not freq[j]:
                    continue
                freq[j] -= 1
                for k in range(0, 10, 2):
                    if freq[k]:
                        ans.append(100 * i + 10 * j + k)
                freq[j] += 1
            freq[i] += 1
        return ans
```

时间为 O(n+450)，辅助空间为 O(1)，不计输出。

## 边界与验证

零可用于十位和个位。相同数码需要有足够多的副本，完成一轮后要恢复频次。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 数组 · 哈希表 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
