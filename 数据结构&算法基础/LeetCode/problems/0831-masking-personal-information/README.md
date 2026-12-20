# 831. 隐藏个人信息

[力扣中国站原题](https://leetcode.cn/problems/masking-personal-information/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按给定格式遮盖邮箱或电话号码中的部分字符。

## 按邮箱和电话号码分别规范化

通过是否存在 @ 区分两类输入。邮箱转小写后只留用户名首尾，电话提取数字后只保留最后四位并按国际区号长度补星号。

## 为什么成立

题目保证输入合法，邮箱的域名和用户名由唯一的 @ 分开。电话固定有十位本地号码，超出部分的长度恰好决定需要显示多少个区号占位符。

## Python 3 实现

```python
class Solution:
    def maskPII(self, s):
        if "@" in s:
            user, domain = s.lower().split("@")
            return user[0] + "*****" + user[-1] + "@" + domain
        digits = "".join(c for c in s if c.isdigit())
        prefix = "+" + "*" * (len(digits) - 10) + "-" if len(digits) > 10 else ""
        return prefix + "***-***-" + digits[-4:]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

邮箱中间固定五个星号。没有区号时不附加加号或额外连字符。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
