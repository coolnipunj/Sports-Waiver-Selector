import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import axios from 'axios'

interface PlayerRanking {
  player_id: string
  player_name: string
  position: string
  team: string
  rank: number
  predicted_points: number
  confidence_interval: [number, number]
}

interface RankResponse {
  user_id: string
  week: number
  model_version: string
  rankings: PlayerRanking[]
  generated_at: string
}

function App() {
  const [week, setWeek] = useState(13)
  const [position, setPosition] = useState<string>('all')
  const [topN, setTopN] = useState(20)

  const { data, isLoading, error } = useQuery({
    queryKey: ['rankings', week, position, topN],
    queryFn: async () => {
      const response = await axios.post<RankResponse>('/api/rank', {
        user_id: 'demo_user',
        week,
        position: position === 'all' ? null : position,
        top_n: topN,
      })
      return response.data
    },
  })

  return (
    <div className="min-h-screen bg-gray-900 text-white p-8">
      <div className="max-w-7xl mx-auto">
        <header className="mb-8">
          <h1 className="text-4xl font-bold mb-2">Waiver Wire Recommender</h1>
          <p className="text-gray-400">ML-powered fantasy football waiver rankings</p>
        </header>

        {/* Filters */}
        <div className="bg-gray-800 rounded-lg p-6 mb-8">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label className="block text-sm font-medium mb-2">Week</label>
              <input
                type="number"
                min="1"
                max="18"
                value={week}
                onChange={(e) => setWeek(Number(e.target.value))}
                className="w-full bg-gray-700 rounded px-3 py-2"
              />
            </div>
            
            <div>
              <label className="block text-sm font-medium mb-2">Position</label>
              <select
                value={position}
                onChange={(e) => setPosition(e.target.value)}
                className="w-full bg-gray-700 rounded px-3 py-2"
              >
                <option value="all">All Positions</option>
                <option value="QB">QB</option>
                <option value="RB">RB</option>
                <option value="WR">WR</option>
                <option value="TE">TE</option>
              </select>
            </div>
            
            <div>
              <label className="block text-sm font-medium mb-2">Top N</label>
              <input
                type="number"
                min="5"
                max="50"
                value={topN}
                onChange={(e) => setTopN(Number(e.target.value))}
                className="w-full bg-gray-700 rounded px-3 py-2"
              />
            </div>
          </div>
        </div>

        {/* Rankings Table */}
        {isLoading && (
          <div className="text-center py-12">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto"></div>
            <p className="mt-4 text-gray-400">Loading rankings...</p>
          </div>
        )}

        {error && (
          <div className="bg-red-900/20 border border-red-500 rounded-lg p-4">
            <p className="text-red-400">Error loading rankings. Please try again.</p>
          </div>
        )}

        {data && (
          <div>
            <div className="bg-gray-800 rounded-lg overflow-hidden">
              <table className="w-full">
                <thead className="bg-gray-700">
                  <tr>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Rank</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Player</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Position</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Team</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Predicted Points</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-300 uppercase">Range</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-700">
                  {data.rankings.map((player) => (
                    <tr key={player.player_id} className="hover:bg-gray-700/50 transition">
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-blue-400 font-bold">{player.rank}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap font-medium">{player.player_name}</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="px-2 py-1 text-xs font-semibold rounded bg-blue-900 text-blue-200">
                          {player.position}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-gray-400">{player.team}</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-green-400 font-semibold">{player.predicted_points.toFixed(1)}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-400">
                        {player.confidence_interval[0].toFixed(1)} - {player.confidence_interval[1].toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 text-sm text-gray-400 text-center">
              Model: {data.model_version} | Generated: {new Date(data.generated_at).toLocaleString()}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
