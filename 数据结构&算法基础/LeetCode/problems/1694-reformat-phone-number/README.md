# 1694. 重新格式化电话号码

[力扣中国站原题](https://leetcode.cn/problems/reformat-phone-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

去除电话号码的原分隔符，再按指定的两位或三位分组规则重排。

## 先取三位分组再按尾部长度收尾

收集所有数字。在剩余超过四位时取走三位，最后若剩四位就拆成两组两位，否则将剩下的两位或三位作为一组。

## 为什么成立

三位优先且最后不能留一位。剩余五位以上时取三位还可留下至少两位，剩四位时只能按二加二划分，因此各步都符合规定。

## Python 3 实现

```python
class Solution:
    def reformatNumber(self, number):
        digits = number.replace(" ", "").replace("-", "")
        parts = []
        i = 0
        while len(digits) - i > 4:
            parts.append(digits[i : i + 3])
            i += 3
        if len(digits) - i == 4:
            parts.append(digits[i : i + 2])
            i += 2
        parts.append(digits[i:])
        return "-".join(parts)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

输入允许空格和连字符混合出现。数字顺序和开头的零都要保留。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
