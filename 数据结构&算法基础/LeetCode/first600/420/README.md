# 420. 强密码检验器

困难 · 算法 · [原题](https://leetcode.cn/problems/strong-password-checker/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../419/README.md) · [下一题](../421/README.md)

按给定的长度、字符类型和连续重复限制，求将字符串调整为合规形式的最少编辑次数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/strong-password-checker/submissions/764048790/) | 54/54 | 1 ms | 14.29% | 19.3 MB | 40.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/strong-password-checker/submissions/764159974/) | 54/54 | 0 ms | 100.00% | 19.2 MB | 86.96% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按连续段长度对三的余数分配删除次数

长度不足时优先插入缺失类型。正常长度下，连续相同字符每三个需要一次替换。超长时先把必须删除的字符分给长度模三余零、余一的长段，剩余每三次删除再抵一次替换。

### 为什么成立

长度为 3q+r 的连续段起初需要 q 次替换，首次减少一次替换要删 r+1 个字符，再往后每次要删三个。优先使用代价最低的删除机会，余下替换可同时补齐缺失类型。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

只把长度至少三的段列入删除优先级。补类型和打断重复可以在同一位置完成，两项需求取最大值。

### Python 3 · 基础解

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

## 只扫描需要拆分的重复段并分类统计

匹配长度至少三的连续段，统计替换总数，以及删一位或两位即可少做一次替换的段数。超长时先花掉最划算的删除额度。

每个长为 L 的连续段需要向下取整的 L 除以三次替换。第一次减少替换所需的删除数由余数决定，以后每次都要三次。按代价递增使用必须执行的删除最优，替换还可同时补足缺失类别。

时间为 O(n)，辅助空间为 O(1)，按题设长度范围。长度小于六时用插入同时补足类别和拆段。没有重复段时多余删除不会抵消类别要求。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

连续等字符段每满三位就需要一次替换。超长时必须删除字符，先在长度模三为零的段删一个，再在余一的段删两个，最后每删三个减少一次替换。替换还可同时补足字符种类。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int strongPasswordChecker(string password) {
        int n = password.size(), missing = 3, rep = 0, ones = 0, twos = 0;
        bool upper = false, lower = false, digit = false;
        for (int i = 0; i < n;) {
            char c = password[i];
            if (c >= 'A' && c <= 'Z') upper = true;
            if (c >= 'a' && c <= 'z') lower = true;
            if (c >= '0' && c <= '9') digit = true;
            int start = i++;
            while (i < n && password[i] == c)
                i++;
            int len = i - start;
            if (len >= 3) {
                rep += len / 3;
                if (len % 3 == 0) ones++;
                if (len % 3 == 1) twos++;
            }
        }
        if (upper) missing--;
        if (lower) missing--;
        if (digit) missing--;
        if (n < 6) return max(missing, 6 - n);
        if (n <= 20) return max(missing, rep);
        int drop = n - 20, left = drop;
        int use = min(ones, left);
        rep -= use;
        left -= use;
        use = min(twos, left / 2);
        rep -= use;
        left -= use * 2;
        rep = max(0, rep - left / 3);
        return drop + max(rep, missing);
    }
};
```

### Java

```java
class Solution {
    public int strongPasswordChecker(String password) {
        int n = password.length(), missing = 3, rep = 0, ones = 0, twos = 0;
        boolean upper = false, lower = false, digit = false;
        for (int i = 0; i < n;) {
            char c = password.charAt(i);
            if (c >= 'A' && c <= 'Z') upper = true;
            if (c >= 'a' && c <= 'z') lower = true;
            if (c >= '0' && c <= '9') digit = true;
            int start = i++;
            while (i < n && password.charAt(i) == c)
                i++;
            int len = i - start;
            if (len >= 3) {
                rep += len / 3;
                if (len % 3 == 0) ones++;
                if (len % 3 == 1) twos++;
            }
        }
        if (upper) missing--;
        if (lower) missing--;
        if (digit) missing--;
        if (n < 6) return Math.max(missing, 6 - n);
        if (n <= 20) return Math.max(missing, rep);
        int drop = n - 20, left = drop;
        int use = Math.min(ones, left);
        rep -= use;
        left -= use;
        use = Math.min(twos, left / 2);
        rep -= use;
        left -= use * 2;
        rep = Math.max(0, rep - left / 3);
        return drop + Math.max(rep, missing);
    }
}
```

## 本地复核

基础解 通过 3 + 74 组、对照解 通过 3 + 74 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
