# 389. 找不同

[力扣中国站原题](https://leetcode.cn/problems/find-the-difference/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/find-the-difference/submissions/764047156/)已核对 54/54 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 86.48%。 [查看同语言对比](../../官方判题.md)

第二个字符串由第一个串随机打乱并加入一个字母形成，找出该字母。

## 用字符编码总和消去重排部分

将各字符转换为整数编码，分别求和后相减，再把差值转回字符。

## 为什么成立

重新排列不改变编码总和。原有的每一份字符都会抵消，差值正好是唯一新增字符的编码。

## Python 3 实现

```python
class Solution:
    def findTheDifference(self, s, t):
        return chr(sum(map(ord, t)) - sum(map(ord, s)))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

新增字符可能在原串中已出现多次。只比较字符集合无法识别这种情况。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
