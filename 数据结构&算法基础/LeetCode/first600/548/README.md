# 548. 将数组分割成和相等的子数组

困难 · 算法 · [原题](https://leetcode.cn/problems/split-array-with-equal-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../547/README.md) · [下一题](../549/README.md)

删除三个切点，判断能否得到四个等和的非空连续区间。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0548.Split%20Array%20with%20Equal%20Sum/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 固定中间切点并匹配左右段和

固定中间切点，枚举左切点收集前两段相等时的和。再从右侧枚举右切点，检查后两段是否同和且命中集合。

### 为什么成立

固定中点后左右切点互不影响，只需匹配各自产生的公共和。每种合法切分均会在它的中间切点被枚举。

时间复杂度为 `O(n²) 期望`，辅助空间为 `O(n)`。

### 边界条件

前缀和区间需跳过切点本身。切点之间至少保留一个元素，含负数也无需单调性。

### Python 3

```python
from itertools import accumulate


class Solution:
    def splitArray(self, nums):
        n = len(nums)
        prefix = list(accumulate(nums, initial=0))
        for mid in range(3, n - 3):
            left = {
                prefix[i]
                for i in range(1, mid - 1)
                if prefix[i] == prefix[mid] - prefix[i + 1]
            }
            if not left:
                continue
            for k in range(mid + 2, n - 1):
                v = prefix[k] - prefix[mid + 1]
                if v in left and v == prefix[n] - prefix[k + 1]:
                    return True
        return False
```

## C++ 与 Java 的实现细节

固定中间被删除的位置，左侧所有能切成两段等和的值放入集合。右侧若可切成相同的两段且命中集合，便得到四段相等的非空区间。前缀和避开三个切点，期望时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool splitArray(vector<int>& nums) {
        int n = nums.size();
        vector<int> s(n + 1);
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        for (int j = 3; j < n - 3; j++) {
            unordered_set<int> valid;
            for (int i = 1; i < j - 1; i++)
                if (s[i] == s[j] - s[i + 1]) valid.insert(s[i]);
            for (int k = j + 2; k < n - 1; k++) {
                int v = s[k] - s[j + 1];
                if (v == s[n] - s[k + 1] && valid.count(v)) return true;
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean splitArray(int[] nums) {
        int n = nums.length;
        int[] s = new int[n + 1];
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        for (int j = 3; j < n - 3; j++) {
            Set<Integer> valid = new HashSet<>();
            for (int i = 1; i < j - 1; i++)
                if (s[i] == s[j] - s[i + 1]) valid.add(s[i]);
            for (int k = j + 2; k < n - 1; k++) {
                int v = s[k] - s[j + 1];
                if (v == s[n] - s[k + 1] && valid.contains(v)) return true;
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 221 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
