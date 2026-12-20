# 248. 中心对称数 III

困难 · 算法 · [原题](https://leetcode.cn/problems/strobogrammatic-number-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../247/README.md) · [下一题](../249/README.md)

求两个十进制字符串所给闭区间中的中心对称数数量。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0248.Strobogrammatic%20Number%20III/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按前半段数码依次统计排名

先累计比上界短的全部合法长度。对于等长数字，只需决定前半段，每位把比当前数码小的所有分支按剩余选择数一次算完。

### 为什么成立

前半段唯一决定后半段。第一处小于上界就能自由选择剩余数码，完全相等时只需补出镜像再整体比较。高端的含等号计数减去低端的严格计数即可。

时间复杂度为 `O(d) 次小整数运算，d 为最大位数`，辅助空间为 `O(d)`。

### 边界条件

单独零是合法数。奇数长度中心只能选择零、一、八，首位非中心时不得取零。

### Python 3

```python
class Solution:
    def strobogrammaticInRange(self, low, high):
        mirror = {"0": "0", "1": "1", "6": "9", "8": "8", "9": "6"}

        def rank(s, include):
            n = len(s)
            total = 0
            for width in range(1, n):
                total += (
                    3
                    if width == 1
                    else 4 * 5 ** (width // 2 - 1) * (3 if width % 2 else 1)
                )
            half = (n + 1) // 2
            choices = [
                "018" if i == n - 1 - i else "1689" if i == 0 else "01689"
                for i in range(half)
            ]
            tail = 1
            for opts in choices:
                tail *= len(opts)
            for i, opts in enumerate(choices):
                tail //= len(opts)
                total += sum(c < s[i] for c in opts) * tail
                if s[i] not in opts:
                    return total
            v = s[:half] + "".join(mirror[c] for c in reversed(s[: n // 2]))
            return total + int(v < s or (include and v == s))

        return rank(high, True) - rank(low, False)
```

## C++ 与 Java 的实现细节

用小于等于上界的数量减去严格小于下界的数量。短位数直接用组合数计数，等长数字只需按左半串的字典序累计，最后核对镜像拼出的完整数字。位数为 n 时，时间与空间 O(n)。

### C++

```cpp
class Solution {
    int countUp(const string& s, bool include) {
        int n = s.size(), ans = 0, ways = 4;
        for (int i = 1; i < n; i++) {
            if (i == 1)
                ans += 3;
            else {
                ans += ways * (i % 2 ? 3 : 1);
                if (i % 2) ways *= 5;
            }
        }
        int h = (n + 1) / 2;
        vector<string> options(h, "01689");
        options[0] = "1689";
        if (n % 2) options.back() = "018";
        int tail = 1;
        for (auto& v : options)
            tail *= v.size();
        for (int i = 0; i < h; i++) {
            auto& v = options[i];
            tail /= v.size();
            for (char c : v)
                if (c < s[i]) ans += tail;
            if (v.find(s[i]) == string::npos) return ans;
        }
        string x = s.substr(0, h);
        for (int i = n / 2 - 1; i >= 0; i--)
            x += "01----9-86"[s[i] - '0'];
        return ans + (x < s || (include && x == s));
    }

public:
    int strobogrammaticInRange(string low, string high) {
        return countUp(high, true) - countUp(low, false);
    }
};
```

### Java

```java
class Solution {
    private int countUp(String s, boolean include) {
        int n = s.length(), ans = 0, ways = 4;
        for (int i = 1; i < n; i++) {
            if (i == 1)
                ans += 3;
            else {
                ans += ways * (i % 2 == 1 ? 3 : 1);
                if (i % 2 == 1) ways *= 5;
            }
        }
        int h = (n + 1) / 2;
        String[] options = new String[h];
        Arrays.fill(options, "01689");
        options[0] = "1689";
        if (n % 2 == 1) options[h - 1] = "018";
        int tail = 1;
        for (String v : options)
            tail *= v.length();
        for (int i = 0; i < h; i++) {
            String v = options[i];
            tail /= v.length();
            for (int j = 0; j < v.length(); j++)
                if (v.charAt(j) < s.charAt(i)) ans += tail;
            if (v.indexOf(s.charAt(i)) < 0) return ans;
        }
        StringBuilder x = new StringBuilder(s.substring(0, h));
        for (int i = n / 2 - 1; i >= 0; i--)
            x.append("01----9-86".charAt(s.charAt(i) - '0'));
        int cmp = x.toString().compareTo(s);
        return ans + (cmp < 0 || (include && cmp == 0) ? 1 : 0);
    }
    public int strobogrammaticInRange(String low, String high) {
        return countUp(high, true) - countUp(low, false);
    }
}
```

## 本地复核

Python 3 通过 403 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
