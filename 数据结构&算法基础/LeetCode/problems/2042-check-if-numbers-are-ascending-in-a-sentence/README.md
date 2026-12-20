# 2042. 检查句子中的数字是否递增

[力扣中国站原题](https://leetcode.cn/problems/check-if-numbers-are-ascending-in-a-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

判断句子中出现的数字是否按值严格递增。

## 按出现顺序只比较相邻数字词

按空格拆分句子，遇到数字词就转成整数，检查是否大于上一个数字并更新记录。

## 为什么成立

严格小于关系可传递，所有相邻数字都递增就能保证任意靠前的数字小于靠后的数字。只需保存最近一个数字。

## Python 3 实现

```python
class Solution:
    def areNumbersAscending(self, s):
        last = 0
        for token in s.split():
            if token[0].isdigit():
                x = int(token)
                if x <= last:
                    return False
                last = x
        return True
```

时间为 O(n)，辅助空间为 O(n)，含分词结果。

## 边界与验证

数字词均为正，初值可设为零。必须按整数值比较，不能用字典序。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
