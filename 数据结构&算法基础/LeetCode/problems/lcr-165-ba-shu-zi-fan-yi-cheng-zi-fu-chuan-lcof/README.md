# LCR 165. 解密数字

[力扣中国站原题](https://leetcode.cn/problems/ba-shu-zi-fan-yi-cheng-zi-fu-chuan-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

将非负整数中的数字按零到二十五对应字母，统计不同译码数量。

## 从右向左统计一位与两位译码

扫描到新的高位时，该位可以单独翻译，也可以与右侧一位组合。维护后一个位置和后两个位置开始的译码数，只在两位数位于 10 到 25 时合并两种计数。

## 为什么成立

两类译码由第一个字母消耗的位数区分，不会重复。单独的零也对应一个字母，最短后缀和空后缀都只有一种处理方式。

## Python 3 实现

```python
class Solution:
    def crackNumber(self, ciphertext):
        prev = cur = 1
        while ciphertext >= 10:
            pair = ciphertext % 100
            prev, cur = cur, cur + prev if 10 <= pair <= 25 else cur
            ciphertext //= 10
        return cur
```

时间为 O(log(x+1))，辅助空间为 O(1)。

## 边界与验证

06 不应被视为一个新的两位编码。从整数低位取末两位时，要同时检查下界 10。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
