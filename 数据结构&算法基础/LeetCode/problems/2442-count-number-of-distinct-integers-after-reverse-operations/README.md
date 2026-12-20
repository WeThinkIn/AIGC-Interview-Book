# 2442. 反转之后不同整数的数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-distinct-integers-after-reverse-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

在原数组末尾追加每个原数的十进制反转数，求最后共有多少种不同数字。

## 求原值与十进制反转值的并集

先建立原始数值集合，再按原数组逐项反转十进制数字并转回整数，加入同一集合。最后返回集合大小。

## 为什么成立

结果数组恰好由原始序列和每个原数的一次反转构成，两者加入集合后各个不同数值只占一个位置。

## Python 3 实现

```python
class Solution:
    def countDistinctIntegers(self, nums):
        values = set(nums)
        values.update(int(str(x)[::-1]) for x in nums)
        return len(values)
```

时间为 O(nL)，L 为最大数位数，辅助空间为 O(n + L)。

## 边界与验证

尾零反转成前导零时由整数转换自动忽略。新增的元素无需再次反转。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
