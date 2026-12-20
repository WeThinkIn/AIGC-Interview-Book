# 2433. 找出前缀异或的原始数组

[力扣中国站原题](https://leetcode.cn/problems/find-the-original-array-of-prefix-xor/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

给定数组的前缀异或结果，恢复唯一的原始数组。

## 从右向左消去相邻前缀中的公共部分

从最后一个位置向前，把当前前缀与它前一个前缀异或，覆盖回当前位置。第一个前缀保持不变。

## 为什么成立

相邻前缀的公共部分各出现两次，异或后相互消去，只剩当前元素。倒序遍历保证较短的前缀在参与运算时仍是原值。

## Python 3 实现

```python
class Solution:
    def findArray(self, pref):
        for i in range(len(pref) - 1, 0, -1):
            pref[i] ^= pref[i - 1]
        return pref
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只有一个元素时无需修改。结果写回输入数组，若还要保留原始前缀应先复制。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
