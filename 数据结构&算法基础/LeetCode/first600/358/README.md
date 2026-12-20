# 358. K 距离间隔重排字符串

困难 · 算法 · [原题](https://leetcode.cn/problems/rearrange-string-k-distance-apart/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../357/README.md) · [下一题](../359/README.md)

重排字符串，使任意相同字符间的下标差至少为 k，无解时返回空串。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0358.Rearrange%20String%20k%20Distance%20Apart/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用最大堆与冷却队列安排重复字符

堆里只放现在允许使用的字符，优先取剩余次数最多的一个。若还有副本，在当前位置加 k 后才让它重新入堆。

### 为什么成立

同一字符的后续副本都受相同间隔约束，剩余次数越多，最迟首次使用位置越靠前。优先安排可用的最高频字符能避免把需要最长间隔链的字符拖到末尾，冷却队列则保证每次选择均合法。

时间复杂度为 `O(n log(u+1))，u 为字符种数`，辅助空间为 `O(n)，含拼接缓冲`。

### 边界条件

k 不超过一时直接返回原串。如果还需填写位置却没有可用字符，则不能通过插入空闲时间解决。

### Python 3

```python
from collections import Counter, deque
from heapq import heapify, heappop, heappush


class Solution:
    def rearrangeString(self, s, k):
        if k <= 1:
            return s
        q = [(-v, c) for c, v in Counter(s).items()]
        heapify(q)
        cool = deque()
        out = []
        for i in range(len(s)):
            while cool and cool[0][0] <= i:
                _, left, c = cool.popleft()
                heappush(q, (left, c))
            if not q:
                return ""
            left, c = heappop(q)
            out.append(c)
            if left < -1:
                cool.append((i + k, left + 1, c))
        return "".join(out)
```

## C++ 与 Java 的实现细节

记录每种字母的剩余次数和下次最早可用位置。每一步从已解除间隔限制的字母中选剩余次数最多的，优先安排后续压力大的字母。若没有可选项就无法填满。时间 O(26n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    string rearrangeString(string s, int k) {
        if (k <= 1) return s;
        int cnt[26] = {}, release[26] = {}, n = s.size();
        for (char c : s)
            cnt[c - 'a']++;
        for (int i = 0; i < n; i++) {
            int pick = -1;
            for (int j = 0; j < 26; j++)
                if (cnt[j] > 0 && release[j] <= i && (pick < 0 || cnt[j] > cnt[pick])) pick = j;
            if (pick < 0) return "";
            cnt[pick]--;
            release[pick] = i + k;
            s[i] = (char)('a' + pick);
        }
        return s;
    }
};
```

### Java

```java
class Solution {
    public String rearrangeString(String s, int k) {
        if (k <= 1) return s;
        int[] cnt = new int[26], release = new int[26];
        int n = s.length();
        for (int i = 0; i < n; i++)
            cnt[s.charAt(i) - 'a']++;
        StringBuilder ans = new StringBuilder(n);
        for (int i = 0; i < n; i++) {
            int pick = -1;
            for (int j = 0; j < 26; j++)
                if (cnt[j] > 0 && release[j] <= i && (pick < 0 || cnt[j] > cnt[pick])) pick = j;
            if (pick < 0) return "";
            cnt[pick]--;
            release[pick] = i + k;
            ans.append((char) ('a' + pick));
        }
        return ans.toString();
    }
}
```

## 本地复核

Python 3 通过 1249 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
