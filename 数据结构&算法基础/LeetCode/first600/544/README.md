# 544. 输出比赛匹配对

中等 · 算法 · [原题](https://leetcode.cn/problems/output-contest-matches/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../543/README.md) · [下一题](../545/README.md)

按强弱配对规则生成从首轮到决赛的带括号赛程。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0544.Output%20Contest%20Matches/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 逆向展开比赛树

从决赛冠军位置反向展开。若当前轮有 size 个位置，前一轮中合并成第 seed 个位置的两支队伍编号之和为 2×size+1。

### 为什么成立

强弱配对使每个合并位置都沿用较强者的排名。递归恢复左右两个对手，直到位置数等于原始队伍数，恰好逆转每一轮配对。

时间复杂度为 `O(S log n) 上界，S 为结果长度`，辅助空间为 `O(S)，递归深度 O(log n)`。

### 边界条件

队伍数为二的幂，递归每次加倍必能抵达底层。叶子只输出编号。

### Python 3

```python
class Solution:
    def findContestMatch(self, n):
        def render(seed, size):
            if size == n:
                return str(seed)
            other = size * 2 + 1 - seed
            return "(" + render(seed, size * 2) + "," + render(other, size * 2) + ")"

        return render(1, 1)
```

## C++ 与 Java 的实现细节

每轮让排名靠前和靠后的位置成对，结果写回前一半。胜者按原先较高的种子位置继续参赛。各轮累计复制字符串的时间上界 O(n log² n)，当前轮占 O(n log n) 字符。

### C++

```cpp
class Solution {
public:
    string findContestMatch(int n) {
        vector<string> a;
        for (int i = 1; i <= n; i++)
            a.push_back(to_string(i));
        while (n > 1) {
            for (int i = 0; i < n / 2; i++)
                a[i] = "(" + a[i] + "," + a[n - 1 - i] + ")";
            n /= 2;
            a.resize(n);
        }
        return a[0];
    }
};
```

### Java

```java
class Solution {
    public String findContestMatch(int n) {
        String[] a = new String[n];
        for (int i = 0; i < n; i++)
            a[i] = Integer.toString(i + 1);
        while (n > 1) {
            for (int i = 0; i < n / 2; i++) {
                a[i] = "(" + a[i] + "," + a[n - 1 - i] + ")";
                a[n - 1 - i] = null;
            }
            n /= 2;
        }
        return a[0];
    }
}
```

## 本地复核

Python 3 通过 12 项断言、C++ 通过 0 + 10 组、Java 通过 0 + 10 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
