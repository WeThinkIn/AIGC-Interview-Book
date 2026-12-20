# 444. 序列重建

中等 · 算法 · [原题](https://leetcode.cn/problems/sequence-reconstruction/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../443/README.md) · [下一题](../445/README.md)

判断给出的排列是否是所有子序列唯一的最短公共超序列。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0444.Sequence%20Reconstruction/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 相邻次序的必要约束

将数字映射到排列下标，检查所有序列递增，标记出现的元素和直接相邻的下标对。

### 为什么成立

元素全出现时最短长度至少为 n。若任意相邻对缺少约束，调换它们仍保留全部已知次序。所有相邻对都出现时次序被整条链确定。

时间复杂度为 `O(n + S)，S 为所有子序列总长`，辅助空间为 `O(n)`。

### 边界条件

长度为一也要核对元素实际出现。多次遇到同一条约束只标记一次。

### Python 3

```python
class Solution:
    def sequenceReconstruction(self, nums, sequences):
        n = len(nums)
        pos = [0] * (n + 1)
        for i, v in enumerate(nums):
            pos[v] = i
        seen = bytearray(n)
        edges = bytearray(n)
        for seq in sequences:
            last = -2
            for v in seq:
                p = pos[v]
                if p <= last:
                    return False
                seen[p] = 1
                if p == last + 1:
                    edges[p] = 1
                last = p
        return all(seen) and sum(edges) == n - 1
```

## C++ 与 Java 的实现细节

先把所有序列投影到目标排列的下标，遇到非递增顺序立即失败。目标中每对相邻元素都必须在某条序列中直接受约束，否则可以交换产生另一个合法排列。还需检查所有元素都出现过。时间 O(n+输入总长度)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool sequenceReconstruction(vector<int>& nums, vector<vector<int>>& sequences) {
        int n = nums.size();
        vector<int> pos(n + 1);
        for (int i = 0; i < n; i++)
            pos[nums[i]] = i;
        vector<char> seen(n), forced(n);
        for (auto& seq : sequences) {
            int last = -2;
            for (int x : seq) {
                if (x < 1 || x > n || pos[x] <= last) return false;
                int p = pos[x];
                seen[p] = true;
                if (p == last + 1) forced[p] = true;
                last = p;
            }
        }
        for (int i = 0; i < n; i++)
            if (!seen[i] || (i > 0 && !forced[i])) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean sequenceReconstruction(int[] nums, List<List<Integer>> sequences) {
        int n = nums.length;
        int[] pos = new int[n + 1];
        for (int i = 0; i < n; i++)
            pos[nums[i]] = i;
        boolean[] seen = new boolean[n], forced = new boolean[n];
        for (var seq : sequences) {
            int last = -2;
            for (int x : seq) {
                if (x < 1 || x > n || pos[x] <= last) return false;
                int p = pos[x];
                seen[p] = true;
                if (p == last + 1) forced[p] = true;
                last = p;
            }
        }
        for (int i = 0; i < n; i++)
            if (!seen[i] || (i > 0 && !forced[i])) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
