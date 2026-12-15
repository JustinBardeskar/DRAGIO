interface Props {
  decisions: any[];
}

export function AuditTab({ decisions }: Props) {
  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">Decision &amp; System Audit Log (SQLite)</div>
        <span className="badge neutral mono">{decisions.length} entries</span>
      </div>

      {decisions.length === 0 ? (
        <p className="muted">No audit decisions recorded yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time (UTC)</th>
                <th>Stage</th>
                <th>Instrument</th>
                <th>Outcome</th>
                <th>Reason</th>
              </tr>
            </thead>
            <tbody>
              {decisions.map((d: any) => (
                <tr key={d.id}>
                  <td className="mono">{String(d.created_at).slice(0, 19).replace("T", " ")}</td>
                  <td className="mono">{d.stage}</td>
                  <td className="mono">{d.instrument}</td>
                  <td>
                    <span className="badge cyan">{d.outcome}</span>
                  </td>
                  <td>{d.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
