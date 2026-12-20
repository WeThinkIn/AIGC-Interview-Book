# 420. 强密码检验器

[力扣中国站原题](https://leetcode.cn/problems/strong-password-checker/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/strong-password-checker/submissions/764159974/)已核对 54/54 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 86.96%。 [查看同语言对比](../../官方判题.md)

按给定的长度、字符类型和连续重复限制，求将字符串调整为合规形式的最少编辑次数。

## 按连续段长度对三的余数分配删除次数

长度不足时优先插入缺失类型。正常长度下，连续相同字符每三个需要一次替换。超长时先把必须删除的字符分给长度模三余零、余一的长段，剩余每三次删除再抵一次替换。

## 为什么成立

长度为 3q+r 的连续段起初需要 q 次替换，首次减少一次替换要删 r+1 个字符，再往后每次要删三个。优先使用代价最低的删除机会，余下替换可同时补齐缺失类型。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def strongPasswordChecker(self, password):
        n = len(password)
        missing = (
            3
            - int(any(c.islower() for c in password))
            - int(any(c.isupper() for c in password))
            - int(any(c.isdigit() for c in password))
        )
        if n < 6:
            return max(missing, 6 - n)
        runs = [sum(1 for _ in group) for _, group in groupby(password)]
        changes = sum(v // 3 for v in runs)
        if n <= 20:
            return max(missing, changes)
        remove = left = n - 20
        for r in (0, 1):
            count = sum(v >= 3 and v % 3 == r for v in runs)
            take = min(count, left // (r + 1))
            changes -= take
            left -= take * (r + 1)
        changes = max(0, changes - left // 3)
        return remove + max(missing, changes)
```

时间为 O(n)，辅助空间为 O(n)。

## 对照实现 · 只扫描需要拆分的重复段并分类统计

匹配长度至少三的连续段，统计替换总数，以及删一位或两位即可少做一次替换的段数。超长时先花掉最划算的删除额度。

每个长为 L 的连续段需要向下取整的 L 除以三次替换。第一次减少替换所需的删除数由余数决定，以后每次都要三次。按代价递增使用必须执行的删除最优，替换还可同时补足缺失类别。

时间为 O(n)，辅助空间为 O(1)，按题设长度范围。长度小于六时用插入同时补足类别和拆段。没有重复段时多余删除不会抵消类别要求。

```python
import re


class Solution:
    def strongPasswordChecker(self, password):
        n = len(password)
        absent = sum(
            re.search(p, password) is None for p in ("[a-z]", "[A-Z]", "[0-9]")
        )
        if n < 6:
            return max(6 - n, absent)
        replace = one = two = 0
        for match in re.finditer(r"(.)\1{2,}", password):
            length = match.end() - match.start()
            replace += length // 3
            one += length % 3 == 0
            two += length % 3 == 1
        extra = max(0, n - 20)
        use = min(extra, one)
        rest = extra - use
        twice = min(two, rest // 2)
        replace -= use + twice + (rest - 2 * twice) // 3
        return extra + max(absent, replace)
```

## 边界与验证

只把长度至少三的段列入删除优先级。补类型和打断重复可以在同一位置完成，两项需求取最大值。

本地通过 3 组公开输入和 74 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 字符串 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
