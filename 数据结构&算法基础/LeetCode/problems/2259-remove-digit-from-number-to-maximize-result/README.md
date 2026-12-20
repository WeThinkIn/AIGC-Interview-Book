# 2259. 移除指定数字得到的最大结果

[力扣中国站原题](https://leetcode.cn/problems/remove-digit-from-number-to-maximize-result/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

删除一次指定数字，得到尽可能大的十进制数字串。

## 删除首个后继更大的指定数字

从左到右记录指定数字的最后出现位置，若发现某个位置后面紧跟着更大的数字就立刻选它，否则删除最后一次出现。

## 为什么成立

若后继更大，删除当前位置能在最早的差异处把更大的数字提前。若后继更小，保留当前位置更有利。连续相同数字删哪一个效果相同，所以可继续向后比较。

## Python 3 实现

```python
class Solution:
    def removeDigit(self, number, digit):
        idx = -1
        for i, x in enumerate(number):
            if x == digit:
                idx = i
                if i + 1 < len(number) and number[i + 1] > digit:
                    break
        return number[:idx] + number[idx + 1 :]
```

时间为 O(n)，辅助空间为 O(n)，包含切片。

## 边界与验证

题目保证指定数字存在。最后一位没有后继，应保留为最后的备选。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
