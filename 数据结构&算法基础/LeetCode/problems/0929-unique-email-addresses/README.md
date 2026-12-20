# 929. 独特的电子邮件地址

[力扣中国站原题](https://leetcode.cn/problems/unique-email-addresses/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

根据本地名中的点号和加号规则统计实际收到邮件的地址数。

## 规范化本地名后对地址去重

将地址拆成本地名和域名。本地名只保留首个加号之前的内容并删除点号，再用两部分组成的元组去重。

## 为什么成立

规范化恰好消除了规则允许忽略的字符，两封邮件投往同一地址当且仅当这两个元组相同。

## Python 3 实现

```python
class Solution:
    def numUniqueEmails(self, emails):
        seen = set()
        for mail in emails:
            local, domain = mail.split("@")
            seen.add((local.partition("+")[0].replace(".", ""), domain))
        return len(seen)
```

时间为 期望 O(S)，辅助空间为 O(S)。

## 边界与验证

S 为总字符数。域名中的点号必须保留，加号后的内容全部忽略。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
