# 1541. 平衡括号字符串的最少插入次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-insertions-to-balance-a-parentheses-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每个左括号必须匹配连续两个右括号，求使字符串合法的最少插入次数。

## 记录应补右括号数并优先完成半对

遇到左括号增加两个待匹配右括号。若此前只完成了右括号对的一半，先插入一个补全。遇到多余右括号时补一个左括号。

## 为什么成立

半对右括号后出现左括号时，现有字符已不能连续配对，至少插入一个右括号。没有可配左括号时又必须新增左括号。每一步都恰好支付强制的插入费用。

## Python 3 实现

```python
class Solution:
    def minInsertions(self, s):
        need = extra = 0
        for x in s:
            if x == "(":
                if need % 2:
                    extra += 1
                    need -= 1
                need += 2
            else:
                need -= 1
                if need < 0:
                    extra += 1
                    need += 2
        return extra + need
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

扫描结束时尚缺的所有右括号都需补齐，连续多个未匹配的左括号各需一整对右括号。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
