# 2000. 反转单词前缀

[力扣中国站原题](https://leetcode.cn/problems/reverse-prefix-of-word/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

把字符串开头到目标字符第一次出现处的片段反转，其余内容保持原顺序。

## 定位首次出现位置，仅反转此前的前缀

用 find 查找首个位置 i，从该位置向左取到开头，再拼上 i 之后的后缀。

## 为什么成立

首次出现位置唯一确定反转边界。反向切片覆盖前 i+1 个字符且不重不漏，剩余后缀未改变。

## Python 3 实现

```python
class Solution:
    def reversePrefix(self, word, ch):
        i = word.find(ch)
        if i < 0:
            return word
        return word[i::-1] + word[i + 1 :]
```

时间为 O(n)，辅助空间为 O(n) 切片开销。

## 边界与验证

目标不存在时 find 返回负一，必须先返回原串，避免把负下标误当作最后一个字符。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
