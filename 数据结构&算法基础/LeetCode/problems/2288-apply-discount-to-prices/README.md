# 2288. 价格减免

[力扣中国站原题](https://leetcode.cn/problems/apply-discount-to-prices/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

识别句中由美元符号与十进制数字构成的价格词，按百分比打折并保留两位小数。

## 以分为单位进行整数折扣计算

逐个检查单词，要求首字符为美元符号，其余部分非空且都是数字。原价乘剩余百分数得到以分计的整数，再分成元和两位小数。

## 为什么成立

原始金额是整数美元，一个百分点恰好对应每美元一分，故整个折扣过程可以精确地用整数表达。对一百取商和余数就得到两部分。

## Python 3 实现

```python
class Solution:
    def discountPrices(self, sentence, discount):
        words = sentence.split()
        for i, w in enumerate(words):
            if w[0] == "$" and w[1:].isdigit():
                cents = int(w[1:]) * (100 - discount)
                words[i] = f"${cents // 100}.{cents % 100:02d}"
        return " ".join(words)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

单独的美元符号、夹有字母或另一个美元符号的词都不改。折扣为百分之百时输出零元零分。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
