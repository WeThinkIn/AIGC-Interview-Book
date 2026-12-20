# 523. 连续的子数组和

中等 · 算法 · [原题](https://leetcode.cn/problems/continuous-subarray-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../522/README.md) · [下一题](../524/README.md)

判断是否存在长度至少为二且和为 k 的倍数的连续片段。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/continuous-subarray-sum/submissions/764053654/) | 105/105 | 60 ms | 62.82% | 38.7 MB | 81.23% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/continuous-subarray-sum/submissions/764161153/) | 105/105 | 38 ms | 99.63% | 33.9 MB | 95.02% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保留每个余数第一次出现的位置

扫描前缀和的余数，保留每种余数的最早位置。若前缀个数超过两倍余数种数，可以直接返回真。

### 为什么成立

两前缀同余则它们之间的片段和能被 k 整除，最早位置给出了当前余数的最大间距。若有 2k+1 个前缀，至少一个余数出现三次，首尾间距必然至少为二。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(min(n,k))`。

### 边界条件

空前缀记在下标负一。单个零不能独自构成合法片段。

### Python 3 · 基础解

```python
class Solution:
    def checkSubarraySum(self, nums, k):
        if len(nums) >= 2 * k:
            return True
        seen = {0: -1}
        s = 0
        for i, x in enumerate(nums):
            s = (s + x) % k
            first = seen.setdefault(s, i)
            if i - first >= 2:
                return True
        return False
```

## 延迟一步登记前缀余数

每轮计算当前前缀余数，先查集合，再把上一个前缀余数加入集合。这样无需额外保存每个余数对应的下标。

查询时集合中仅有至少相隔两个元素的旧前缀。余数相同即说明中间这段能被 k 整除，长度条件也自动满足。

时间为 O(n) 期望时间，辅助空间为 O(min(n,k))。空前缀的余数为零，但要等首个元素检查完才可加入，避免把单个零误判为合法答案。

### Python 3 · 对照解

```python
class Solution:
    def checkSubarraySum(self, nums, k):
        seen = set()
        prev = cur = 0
        for v in nums:
            cur = (cur + v) % k
            if cur in seen:
                return True
            seen.add(prev)
            prev = cur
        return False
```

## C++ 与 Java 的实现细节

两段前缀和模 k 的余数相同，中间部分的和就是 k 的倍数。每个余数只留最早位置，以便判断间距是否至少为二。前缀运算使用 64 位，期望时间 O(n)，空间 O(min(n+1,k))。

### C++

```cpp
class Solution {
public:
    bool checkSubarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> first{{0, -1}};
        long long r = 0;
        for (int i = 0; i < nums.size(); i++) {
            r = (r + nums[i]) % k;
            auto [it, fresh] = first.emplace((int)r, i);
            if (!fresh && i - it->second >= 2) return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean checkSubarraySum(int[] nums, int k) {
        Map<Integer, Integer> first = new HashMap<>();
        first.put(0, -1);
        long r = 0;
        for (int i = 0; i < nums.length; i++) {
            r = (r + nums[i]) % k;
            Integer p = first.putIfAbsent((int) r, i);
            if (p != null && i - p >= 2) return true;
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 3 + 50 组、对照解 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
